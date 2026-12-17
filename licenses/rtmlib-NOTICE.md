RTMPose helpers from https://github.com/Tau-J/rtmlib (Apache-2.0).
Downloaded main source ZIP SHA-256
`0c21e062674e31b92218974727fe5126e4cae365abff6f243f93d37d22f16df7`.

Modified by the skeleton-privacy contributors for local inference, 2026-12-17.
Only the 2D SimCC pose path is used. Reduced imports, omitted heatmap and
OpenPose conversions, retained the byte-level normalization lookup, and
substituted a local ONNX Runtime adapter for BaseTool. The detector wrapper
in this distribution is a project-specific reader for prefiltered person
boxes. No general YOLOX decoder, automatic weight download or model is included.
