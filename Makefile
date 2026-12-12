build:
	@cargo build --workspace

check:
	@cargo check --workspace --all-targets --all-features

fmt:
	@cargo +nightly fmt --all

lint:
	@cargo +nightly fmt --all -- --check
	@cargo clippy --workspace --all-targets --all-features -- -D warnings -W clippy::pedantic -W clippy::unwrap_used -W clippy::expect_used -W clippy::indexing_slicing -W clippy::panic

doc:
	@RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps

test:
	@cargo nextest run --workspace --all-features
	@cargo test --workspace --all-features --doc

audit:
	@cargo audit
	@cargo deny check

ci: lint doc test audit

install:
	@cargo install --path apps/cli --force

doc-backend:
	@if command -v clade >/dev/null 2>&1 && clade auth status --json 2>/dev/null | grep -q '"origin"'; then \
		echo clade; \
	elif command -v clade >/dev/null 2>&1; then \
		echo "clade is installed but not logged in: run 'clade login' (or 'clade doctor')" >&2; \
		exit 1; \
	else \
		echo local; \
	fi

check-agent-sync:
	@cmp -s CLAUDE.md AGENTS.md || { \
		echo "AGENTS.md must stay in sync with CLAUDE.md"; \
		echo "Update both files with the same shared project instructions."; \
		exit 1; \
	}
	@tmp_dir=$$(mktemp -d); \
	trap 'rm -rf "$$tmp_dir"' EXIT; \
	cp -R .claude/skills "$$tmp_dir/expected-skills"; \
	find "$$tmp_dir/expected-skills" -name SKILL.md -exec perl -0pi -e 's/CLAUDE\.md/AGENTS.md/g; s/Claude/Codex/g; s/claude/codex/g' {} +; \
	diff -ru --exclude agents "$$tmp_dir/expected-skills" .agents/skills || { \
		echo "Codex skills must stay in sync with Claude skills after Claude-to-Codex renaming."; \
		echo "Update .claude/skills first, then mirror the shared content into .agents/skills."; \
		exit 1; \
	}

VERSION := $(shell sed -n 's/^version = "\([^"]*\)"/\1/p' Cargo.toml | head -n 1)
RELEASE_TAG := v$(VERSION)
RELEASE_PKG := acemusic-$(RELEASE_TAG)-aarch64-apple-darwin
SIGN_IDENTITY ?= Developer ID Application: Tian Chen (P5YL2MWHJ8)

package-macos:
	@MACOSX_DEPLOYMENT_TARGET=14.0 cargo build --release --locked --bin acemusic
	@BIN_PATH=$$(cargo metadata --format-version=1 --no-deps | python3 -c "import json,sys,os; print(os.path.join(json.load(sys.stdin)['target_directory'], 'release', 'acemusic'))"); \
	ACTUAL_MINOS=$$(otool -l "$$BIN_PATH" | awk '/minos/{print $$2; exit}'); \
	echo "Built binary minos=$$ACTUAL_MINOS (target <= 14.0)"; \
	rm -rf "dist/$(RELEASE_PKG)" "dist/$(RELEASE_PKG).tar.gz" "dist/$(RELEASE_PKG).tar.gz.sha256"; \
	mkdir -p "dist/$(RELEASE_PKG)"; \
	cp "$$BIN_PATH" "dist/$(RELEASE_PKG)/acemusic"; \
	cp LICENSE.md README.md README.zh-CN.md "dist/$(RELEASE_PKG)/"; \
	chmod +x "dist/$(RELEASE_PKG)/acemusic"; \
	if [ -n "$(SIGN_IDENTITY)" ] && security find-identity -v -p codesigning 2>/dev/null | grep -Fq "$(SIGN_IDENTITY)"; then \
		echo "Signing dist/$(RELEASE_PKG)/acemusic with: $(SIGN_IDENTITY)"; \
		codesign --force --options runtime --timestamp --sign "$(SIGN_IDENTITY)" "dist/$(RELEASE_PKG)/acemusic"; \
		codesign --verify --deep --strict --verbose=2 "dist/$(RELEASE_PKG)/acemusic"; \
	fi; \
	(cd dist && COPYFILE_DISABLE=1 tar -czf "$(RELEASE_PKG).tar.gz" "$(RELEASE_PKG)" && shasum -a 256 "$(RELEASE_PKG).tar.gz" > "$(RELEASE_PKG).tar.gz.sha256"); \
	ls -lh "dist/$(RELEASE_PKG)/acemusic" "dist/$(RELEASE_PKG).tar.gz" "dist/$(RELEASE_PKG).tar.gz.sha256"

publish-release: package-macos
	@git diff --quiet || { echo "Working tree is dirty; commit changes before publishing a release." >&2; exit 1; }
	@git rev-parse "$(RELEASE_TAG)" >/dev/null 2>&1 && { echo "Tag $(RELEASE_TAG) already exists; bump version first." >&2; exit 1; } || true
	@git tag -a "$(RELEASE_TAG)" -m "Release $(RELEASE_TAG)"
	@git push origin "$(RELEASE_TAG)"
	@gh release create "$(RELEASE_TAG)" \
		"dist/$(RELEASE_PKG).tar.gz" \
		"dist/$(RELEASE_PKG).tar.gz.sha256" \
		--title "$(RELEASE_TAG) — Zero-MLX Native Apple Metal 3/4 Engine, Studio & CLI" \
		--generate-notes
	@gh api "repos/tyrchen/acemusic-rs/releases?per_page=10" > docs/releases.json
	@echo "Published $(RELEASE_TAG) and refreshed docs/releases.json"

release:
	@cargo release tag --execute
	@git cliff -o CHANGELOG.md
	@git commit -a -n -m "Update CHANGELOG.md" || true
	@git push origin master
	@cargo release push --execute

update-submodule:
	@git submodule update --init --recursive --remote

probe:
	@cargo run -p acemusic-cli --bin acemusic -- info

studio-synthetic:
	@cargo run -p acemusic-cli --bin acemusic -- serve --synthetic --open

serve-synthetic:
	@cargo run -p acemusic-cli --bin acemusic -- serve --synthetic

test-real-checkpoint:
	@cargo test --release -p ace-music-pipeline --test real_checkpoint -- --ignored --nocapture

.PHONY: build check fmt lint doc test audit ci install doc-backend check-agent-sync package-macos publish-release release update-submodule probe studio-synthetic serve-synthetic test-real-checkpoint
