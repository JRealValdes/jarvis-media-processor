# Visual matching foundations

Issue [#5](https://github.com/JRealValdes/jarvis-media-processor/issues/5). Strategy context: [#16](https://github.com/JRealValdes/jarvis-media-processor/issues/16).

## Approach

1. Sample frames from **base** and **donor** with FFmpeg (`fps=JMP_VIDEO_SAMPLE_FPS`, default 1.0).
2. At extract time, **downscale** so the long edge is ≤ `JMP_VIDEO_EXTRACT_MAX_EDGE` (default 640) and write **JPEG** by default (`JMP_VIDEO_EXTRACT_IMAGE_FORMAT=jpg`) — enough for pHash, far cheaper than full-res PNG.
3. Normalize each frame in Python: RGB, optional letterbox/pillarbox crop, downscale to `JMP_VIDEO_NORMALIZE_SIZE`.
4. Compute perceptual hash (`imagehash.phash`).
5. For each base frame, keep donor candidates within a Hamming-distance threshold and convert distance → confidence.

A complete extract writes `extract_manifest.json` under the frame dir. On retry, matching source + settings reuse cached frames (no FFmpeg).

## Cost / quality notes

| Aspect | Notes |
|--------|--------|
| Cost | Dominated by FFmpeg decode + on-disk samples. Downscale + JPEG cut I/O vs native 4K PNG. At 1 fps, a 2h film ≈ 7200 frames/side. Align runs strategy-0 on frames/envelopes first and skips dense matching when the cheap lock accepts. Lower fps is not a safe substitute for that first pass: catalog locks degrade below 1 fps. |
| Strengths | Cheap, deterministic, decent under mild scale/letterbox/compression. |
| Limits | Channel logos / burned-in overlays / heavy color grading can inflate distances. Cropping bars helps AR differences; logos are **not** magically ignored yet (optional ROI later). |
| Next | Fuse with acoustic landmarks in #6; no heavy embeddings unless pHash proves insufficient on real pairs. |

## CLI

```bash
uv run jmp match-visual path/to/base.mkv path/to/donor.mkv -w .jmp/visual-match
```
