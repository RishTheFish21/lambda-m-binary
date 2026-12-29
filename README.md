# λM in binary

[λM](https://github.com/Gabfuwak/lambda-m), the untyped lambda calculus with a single primitive for handwritten digit classification, rewritten with a pure binary program format.

[![The 19-byte program classifying digits as they are drawn](demo/demo.gif)](demo/lambda-m-19-bytes.mp4)

## Hello, world!

The traditional greeting is still **7**.

```sh
cc -std=c11 -O2 -ffp-contract=off lambda-b.c -lm -o lambda-b
./lambda-b examples/digit19.lmb examples/seven.raw
# 7
```

## Language

A program is a single closed term, written as bits.

| Bits | Meaning |
| --- | --- |
| `1`…`1` `0` | Variable: n + 1 ones, then a zero, for de Bruijn index n |
| `00` t | Abstraction with body t |
| `010` f t | Application of f to t |
| `011` followed by 149 bits | `M`, a function from images to Church numerals |

Index 0 refers to the nearest binder. The last byte is padded with zeros.

Evaluation is call-by-name. Church numerals print in decimal by default. Use `--term` to see the normal form, in λM's text notation.

```sh
./lambda-b examples/two.lmb          # 2
./lambda-b --term examples/two.lmb   # \\@1@10
```

## MNIST

The [greeting program](examples/digit19.lmb) occupies 19 bytes, including all weights but excluding the interpreter. The first three bits are `M`; the rest are weights.

```text
7F 4D B4 B9 66 E8 48 7A 53 0A 0B 1C A8 3E B4 FD 2C B2 74
```

The interpreter applies the program to the supplied image: 28 × 28 grayscale bytes in row-major order, white on black, without a header. Use `-` for standard input or `--batch` for a stream of images, one result per line.

```sh
./lambda-b --batch examples/digit19.lmb < examples/seven.raw
# 7
```

MNIST test accuracy: 93.88% (9,388/10,000).

Larger programs need an interpreter built for their size, for example `-DBYTES=23`.

| Program | MNIST test accuracy |
| --- | --- |
| [19 bytes](examples/digit19.lmb) | 93.88% |
| [20 bytes](examples/digit20.lmb) | 94.18% |
| [21 bytes](examples/digit21.lmb) | 94.44% |
| [22 bytes](examples/digit22.lmb) | 94.36% |
| [23 bytes](examples/digit23.lmb) | 95.22% |

## What the interpreter does

It contains no weights and no MNIST data, but it is bigger than λM's (16 KB against 9 KB) and does more:

- It measures edge directions and which background areas are enclosed.
- At startup it draws 3,000 random pen strokes and keeps the 22 feature directions in which they vary most. This takes about a second.
- The weights are 11 codes. Each picks one of 11,956 pseudo-random 2 × 10 matrices.

The feature layout and stroke settings were chosen on 10,000 held-out training images, so the design is tuned to MNIST. The test set was scored once per program size, after those choices.

Training code is in [train](train), and the source of the video is in [demo](demo). Its predictions come from the 19-byte program; the ten digits were picked from test images it gets right, with pen paths reconstructed from the finished images.

## License

Derived from [λM](https://github.com/Gabfuwak/lambda-m), copyright (c) 2026 Lambda M contributors. Same license: [MIT + No Capture](LICENSE) (`LicenseRef-MITNC-1.1`), which is source-available, not open source.
