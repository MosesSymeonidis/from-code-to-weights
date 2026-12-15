# F3 synthesis strategies

Follow the common task brief with your own trial's configured architecture and strategy, which take precedence over the default pair-v2 in that brief. S3 uses the architecture-assisted prefix-v2 graph. It accepts the flat full layer-to-vector map specified in the common task. S2 uses a structured template submission with this JSON format:

```json
{
  "rules": {"layer_name": ["and"], "another_layer_name": ["masked", 1]},
  "patch": {"other_layer": [0, 1, 0]}
}
```

Supply at least two distinct template layers. Explicit patch layers cannot overlap template layers. Omitted layers retain their prior weights. The installed template expansion is:

- `["and"]` → `[1, 1, -1]`
- `["at_least"]` → `[1, -1, 0]`
- `["masked", k]` → `[1, -k]`
- `["subtract_if", k]` → `[1, k, -k]`

Match the layer dimensions in the supplied architecture. The submission interface scores up to three proposals.
