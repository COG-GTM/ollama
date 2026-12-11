package server

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"

	"github.com/ollama/ollama/api"
)

func TestGetBlobsPathRejectsInvalidDigests(t *testing.T) {
	dir := t.TempDir()
	t.Setenv("OLLAMA_MODELS", filepath.Join(dir, "models"))

	valid := "sha256:" + strings.Repeat("a", 64)
	for _, digest := range []string{"", valid, strings.Replace(valid, ":", "-", 1)} {
		if _, err := GetBlobsPath(digest); err != nil {
			t.Errorf("GetBlobsPath(%q) unexpected error: %v", digest, err)
		}
	}

	for _, digest := range []string{
		"../../traversal-test",
		"sha256:../../traversal-test",
		"sha256-" + strings.Repeat("a", 64) + "/../../../traversal-test",
		"sha256:" + strings.Repeat("a", 63),
		"sha256:" + strings.Repeat("A", 64),
		"sha512:" + strings.Repeat("a", 64),
	} {
		if _, err := GetBlobsPath(digest); !errors.Is(err, ErrInvalidDigestFormat) {
			t.Errorf("GetBlobsPath(%q) = %v, want ErrInvalidDigestFormat", digest, err)
		}
	}

	if _, err := os.Stat(filepath.Join(dir, "traversal-test")); !errors.Is(err, os.ErrNotExist) {
		t.Errorf("traversal target was touched: %v", err)
	}
}

func TestPullManifestRequiresColonDigests(t *testing.T) {
	valid := "sha256:" + strings.Repeat("b", 64)
	dash := "sha256-" + strings.Repeat("a", 64)
	for name, m := range map[string]ManifestV2{
		"layer":  {Config: &Layer{Digest: valid}, Layers: []*Layer{{Digest: dash}}},
		"config": {Config: &Layer{Digest: dash}, Layers: []*Layer{{Digest: valid}}},
	} {
		t.Run(name, func(t *testing.T) {
			registry := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				_ = json.NewEncoder(w).Encode(m)
			}))
			t.Cleanup(registry.Close)

			mp := ParseModelPath("http://" + strings.TrimPrefix(registry.URL, "http://") + "/x/y")
			if _, err := pullModelManifest(context.TODO(), mp, &registryOptions{Insecure: true}); !errors.Is(err, ErrInvalidDigestFormat) {
				t.Errorf("pullModelManifest with %s digest %q = %v, want ErrInvalidDigestFormat", name, dash, err)
			}
		})
	}
}

func TestPullRejectsTraversalDigests(t *testing.T) {
	dir := t.TempDir()
	t.Setenv("OLLAMA_MODELS", filepath.Join(dir, "models"))
	t.Setenv("OLLAMA_NOPRUNE", "1")

	victim := filepath.Join(dir, "victim-outside-models")
	if err := os.WriteFile(victim, []byte("keep me"), 0o644); err != nil {
		t.Fatal(err)
	}
	written := filepath.Join(dir, "traversal-test-written")

	blob := []byte("attacker controlled content")
	manifest := ManifestV2{
		SchemaVersion: 2,
		MediaType:     "application/vnd.docker.distribution.manifest.v2+json",
		Config:        &Layer{MediaType: "application/vnd.docker.container.image.v1+json", Digest: "../../traversal-test-written", Size: int64(len(blob))},
		Layers: []*Layer{
			{MediaType: "application/vnd.ollama.image.model", Digest: fmt.Sprintf("sha256:%x", sha256.Sum256(blob)), Size: int64(len(blob))},
			{MediaType: "application/vnd.ollama.image.model", Digest: "../../victim-outside-models", Size: int64(len(blob))},
		},
	}

	var blobRequests atomic.Int32
	registry := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch {
		case strings.HasSuffix(r.URL.Path, "/manifests/latest"):
			_ = json.NewEncoder(w).Encode(manifest)
		case strings.Contains(r.URL.Path, "/blobs/"):
			blobRequests.Add(1)
			w.Header().Set("Content-Length", fmt.Sprint(len(blob)))
			if r.Method != http.MethodHead {
				_, _ = w.Write(blob)
			}
		default:
			http.NotFound(w, r)
		}
	}))
	t.Cleanup(registry.Close)

	s := &Server{}
	srv := httptest.NewServer(s.GenerateRoutes())
	t.Cleanup(srv.Close)

	name := strings.TrimPrefix(registry.URL, "http://") + "/x/y"
	body, _ := json.Marshal(api.PullRequest{Name: name, Insecure: true, Stream: new(bool)})
	req, _ := http.NewRequestWithContext(context.TODO(), http.MethodPost, srv.URL+"/api/pull", bytes.NewReader(body))
	resp, err := srv.Client().Do(req)
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()

	var out struct {
		Error string `json:"error"`
	}
	_ = json.NewDecoder(resp.Body).Decode(&out)
	if !strings.Contains(out.Error, ErrInvalidDigestFormat.Error()) {
		t.Errorf("pull error = %q, want %q", out.Error, ErrInvalidDigestFormat)
	}

	if n := blobRequests.Load(); n != 0 {
		t.Errorf("pull requested %d blobs before rejecting the manifest", n)
	}
	if _, err := os.Stat(written); !errors.Is(err, os.ErrNotExist) {
		t.Errorf("pull wrote outside the blobs directory: %v", err)
	}
	if b, err := os.ReadFile(victim); err != nil || string(b) != "keep me" {
		t.Errorf("pull modified or deleted a file outside the blobs directory: %v", err)
	}
}

func TestPruneLayersRemovesPartialFiles(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", filepath.Join(t.TempDir(), "models"))

	blobs, err := GetBlobsPath("")
	if err != nil {
		t.Fatal(err)
	}

	hex := strings.Repeat("a", 64)
	names := []string{"sha256-" + hex, "sha256-" + hex + "-partial", "sha256-" + hex + "-partial-0", "sha256-123-partial"}
	keep := "sha256-" + strings.Repeat("B", 64)
	for _, name := range append(names, keep) {
		if err := os.WriteFile(filepath.Join(blobs, name), nil, 0o644); err != nil {
			t.Fatal(err)
		}
	}

	if err := PruneLayers(); err != nil {
		t.Fatal(err)
	}

	for _, name := range names {
		if _, err := os.Stat(filepath.Join(blobs, name)); !errors.Is(err, os.ErrNotExist) {
			t.Errorf("%s was not pruned: %v", name, err)
		}
	}

	if _, err := os.Stat(filepath.Join(blobs, keep)); err != nil {
		t.Errorf("non-partial file %s was pruned: %v", keep, err)
	}
}
