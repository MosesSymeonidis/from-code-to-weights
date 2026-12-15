# Azure coverage at batch 32

Each cell lists the number of complete groups out of five and the selected protocol. Failure counts follow the protocol. Group records give all prior attempts and the original errors.

| Algorithm | Method | 16×16 | 32×32 | 64×32 | 64×64 | 128×64 | 128×128 | 256×128 | 256×256 |
|---|---|---|---|---|---|---|---|---|---|
| A | Python | 5/5 archive | 5/5 archive | 5/5 archive | 5/5 archive | 5/5 archive | 5/5 archive | 5/5 archive | 5/5 targeted |
| A | Optimized C | 5/5 archive | 5/5 archive | 5/5 archive | 5/5 archive | 5/5 archive | 5/5 archive | 5/5 archive | 5/5 targeted |
| A | Direct | 5/5 archive | 5/5 archive | 5/5 archive | 5/5 archive | 5/5 archive | 5/5 archive | 5/5 archive | 5/5 targeted |
| A | S3 | 5/5 archive | 5/5 archive | 5/5 archive | 5/5 archive | 5/5 archive | 5/5 archive | 5/5 archive | 5/5 targeted |
| A | S3-Opt | 5/5 archive | 5/5 archive | 5/5 archive | 5/5 archive | 5/5 archive | 5/5 archive | 5/5 archive | 5/5 targeted |
| B | Python | 5/5 archive | 5/5 archive | 5/5 archive | 5/5 archive | 5/5 archive | 5/5 archive | 5/5 archive | 5/5 targeted |
| B | Optimized C | 5/5 archive | 5/5 archive | 5/5 archive | 5/5 archive | 5/5 archive | 5/5 archive | 5/5 archive | 5/5 targeted |
| B | Direct | 5/5 archive | 5/5 archive | 5/5 archive | 5/5 archive | 5/5 archive | 5/5 archive | 5/5 archive | 5/5 targeted |
| B | S3 | 5/5 archive | 5/5 archive | 5/5 archive | 5/5 archive | 5/5 archive | 5/5 archive | 5/5 archive | 5/5 targeted |
| B | S3-Opt | 5/5 archive | 5/5 archive | 5/5 archive | 5/5 archive | 5/5 archive | 5/5 archive | 5/5 archive | 5/5 targeted |
| C | Python | 5/5 archive | 5/5 archive | 5/5 archive | 5/5 archive | 5/5 revised | 5/5 revised | 5/5 revised | 5/5 targeted |
| C | Optimized C | 5/5 archive | 5/5 archive | 5/5 archive | 5/5 archive | 5/5 revised | 5/5 revised | 5/5 revised | 5/5 targeted |
| C | Direct compact | 5/5 archive | 5/5 archive | 5/5 archive | 5/5 archive | 5/5 revised | 5/5 revised | 5/5 revised | 5/5 targeted |
| C | Direct dense | 5/5 archive | 5/5 archive | 5/5 archive | 5/5 archive | 5/5 revised | 5/5 revised | 5/5 revised | 5/5 targeted |
| C | S3 | 5/5 archive | 5/5 archive | 5/5 archive | 5/5 archive | 5/5 revised | 5/5 revised | 0/5 revised, 5 memory admission | 0/5 targeted, 5 memory admission |
| C | S3-Opt | 5/5 archive | 5/5 archive | 5/5 archive | 5/5 archive | 5/5 revised | 5/5 revised | 5/5 revised | 5/5 targeted |
