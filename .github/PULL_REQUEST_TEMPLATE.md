## What and why

<!-- What does this change, and what problem does it solve? Link the issue if there is one. -->

## How it was tested

<!-- Commands you ran, hardware (GPU / --cpu), anything that could not be tested. -->

## Checklist

- [ ] Builds without new warnings (`cmake --build build`)
- [ ] `ctest --test-dir build --output-on-failure` passes, and no test needs a camera
- [ ] Behaviour changes only where this description says so
- [ ] `--help`, the documentation and `CHANGELOG.md` are updated for anything user-visible
- [ ] New or replaced model weights have their licence and source in `models/README.md` and their checksums in `models/SHA256SUMS`
- [ ] No pictures of people and no local paths or personal data in the change
