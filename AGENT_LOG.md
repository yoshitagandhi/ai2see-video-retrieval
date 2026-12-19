# Agent log

Short record of instructions given to the coding agent, the checks run on its output,
and the decisions taken. Each check was run on the real clips or the real model output.

| # | Instruction | Check | Decision |
|---|---|---|---|
| 1 | Load OpenAI CLIP with open_clip as `ViT-B-32`, weights `openai`, and build the index. | Read the full console log of the first real index and search run instead of only the answers. It contained "QuickGELU mismatch between final model config (quick_gelu=False) and pretrained tag 'openai' (quick_gelu=True)". | Switched to `ViT-B-32-quickgelu`, re-indexed, confirmed the warning was gone and compared answers before and after (Q05 changed). Old outputs kept in `experiments/stage1_gelu_bug/`. |
| 2 | Encode frames with CLIP's standard preprocessing. | Drew the centre-crop window on real 1920x1080 frames: 44% of each frame is discarded, and the bus at V2 16 s was cut in half. | Letterbox frames into a square before encoding (`retrieval/encoder.py`); checked with `docs/what_clip_sees.png`. |
| 3 | Make thumbnails with ffmpeg's fps filter to review the clips. | Compared the thumbnail time labels with frames decoded at exact times: the labels were about 2 s off. | Timestamps come from `frame_index / fps`; our frames at 16.0, 36.0 and 52.5 s were pixel-identical to ffmpeg's. The contact sheet re-reads frames from the MP4 at the reported time. |
| 4 | Explain the wrong Q05 answer (bus frame for "after the bus ... are gone"). | Ran three variants of Q05 against the same index: the temporal clause alone retrieved only bus frames; without it, only pedestrian frames. | Documented as the weak result in `NOTES.md`; temporal queries need event splitting and ordering, planned for Checkpoint 4. |
