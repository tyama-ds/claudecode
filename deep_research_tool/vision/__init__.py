"""
Image-reading models (VLM) on a LOCAL server: client, benchmark and use.

- ``client``: ``VisionClient`` (one image per request; errors come back
  as ``VisionReply.error``) and ``make_vision_client(api_config)``. It is
  always ``provider="local"``; it is never wrapped in a delegation client
  and never falls back to the text model.
- ``prompts``: the fixed prompts (``PROMPT_VERSION``) and their parsers.
- ``synth``: deterministic synthetic test images (no network).
- ``bench`` / ``profile``: metrics, grades and the profile store outside
  any run folder (``profiles_dir()``).
- ``cli`` / ``web``: the ``vlm-bench`` command and the Web endpoint
  handlers (synthetic images only on the Web).

Values read from images are estimates, never facts. Nothing here is used
unless a VLM model is configured and a use is switched on.

Submodules are imported on demand (PIL / matplotlib stay optional).
"""
