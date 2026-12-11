package server

import (
	"archive/zip"
	"bytes"
	"context"
	"errors"
	"os"
	"path/filepath"
	"testing"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/parser"
)

func zipWithEntry(t *testing.T, name string) []byte {
	t.Helper()
	var buf bytes.Buffer
	zw := zip.NewWriter(&buf)
	w, err := zw.Create(name)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := w.Write([]byte("pwned")); err != nil {
		t.Fatal(err)
	}
	if err := zw.Close(); err != nil {
		t.Fatal(err)
	}
	return buf.Bytes()
}

func TestCreateModelRejectsZipSlip(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())

	outside := t.TempDir()
	cases := map[string]string{
		"relative": "../../../../../../../../.." + filepath.Join(outside, "relative"),
		"absolute": filepath.Join(outside, "absolute"),
	}

	for name, entry := range cases {
		t.Run(name, func(t *testing.T) {
			layer, err := NewLayer(bytes.NewReader(zipWithEntry(t, entry)), "")
			if err != nil {
				t.Fatal(err)
			}
			if _, err := layer.Commit(); err != nil {
				t.Fatal(err)
			}

			commands := []parser.Command{{Name: "model", Args: "@" + layer.Digest}}
			err = CreateModel(context.TODO(), "zipslip", "", "", commands, func(api.ProgressResponse) {})
			if !errors.Is(err, zip.ErrInsecurePath) {
				t.Fatalf("expected zip.ErrInsecurePath, got %v", err)
			}

			if _, err := os.Stat(filepath.Join(outside, name)); !errors.Is(err, os.ErrNotExist) {
				t.Fatalf("zip entry %q was written outside the extraction directory", entry)
			}
		})
	}
}

func TestConvertModelExtractsNestedEntries(t *testing.T) {
	zipPath := filepath.Join(t.TempDir(), "model.zip")
	if err := os.WriteFile(zipPath, zipWithEntry(t, "sub/dir/config.json"), 0o644); err != nil {
		t.Fatal(err)
	}

	_, err := convertModel("nested", zipPath, func(api.ProgressResponse) {})
	if err == nil || err.Error() != "couldn't determine model format" {
		t.Fatalf("expected nested entry to extract and format detection to fail, got %v", err)
	}
}
