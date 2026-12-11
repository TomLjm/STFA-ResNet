# STFA-ResNet

**Joint Spatiotemporal–Frequency Channel Estimation for High-Mobility MIMO-OFDM Systems**  
Jiaming Lin · Tianjin University · IEEE GLOBECOM 2026

STFA-ResNet refines a window of least-squares (LS) channel estimates. A 3D convolutional encoder learns local structure across OFDM symbols, subcarriers and antenna pairs. A bidirectional LSTM uses the rest of the observation window to refine each symbol. The network then reweights its feature channels and predicts a correction to the original LS estimate.

![Figure 1 from the paper. A Doppler-aware preprocessing stage feeds a 3D encoder, BiLSTM, channel attention and a residual estimator. The LS estimate also reaches the output through a skip connection.](assets/architecture.webp)

*Figure 1 from the paper. The PyTorch example begins at the input to Stage 1. In a receiver, the caller supplies the prepared LS window after pilot processing, window selection and any normalization.*

## Follow a window through the model

The input and output both have shape `[B, T, K, S, 2]`. Here `T` counts OFDM symbols, `K` counts subcarriers, and `S = Nr × Nt` indexes receive/transmit antenna pairs. The last axis stores real and imaginary parts. For a channel matrix arranged as `[Nr, Nt]`, the flattened index is `s = rx * Nt + tx`.

| Paper | Operation in the example |
| --- | --- |
| Eqs. (3)–(5), STF encoding | Three padded 3 × 3 × 3 convolutions act on the time, frequency and antenna-pair axes. |
| Eqs. (6)–(7), temporal modeling | At each time step the encoder flattens the full frequency–space feature slice. A BiLSTM processes the resulting sequence. A linear projection restores one feature grid per symbol. |
| Eqs. (8)–(10), channel attention | Global averaging over time, frequency and space produces one descriptor per feature channel. A two-layer sigmoid gate rescales those channels. |
| Eq. (11), residual refinement | A 3D convolution produces the real and imaginary parts of the correction. Adding it to the LS input gives the refined estimate. |
| Eqs. (12)–(14), training objective | The loss sums squared complex reconstruction error and a weighted penalty on first differences of the estimate along time and frequency. It averages the squared Frobenius norms over the batch. |

The [estimator](models.py) and [loss](losses.py) can be read independently. The example uses a small grid because the BiLSTM input and its output projection scale with `K × S × channels`. The grid size, hidden widths and random initialization in the example are for illustration. Trained checkpoints are private.

## Run the CPU example

With Python 3.10 or later, run these commands from the repository root.

```bash
python -m pip install -r requirements.txt
python demo.py
```

The [demo](demo.py) creates a synthetic complex channel, sends orthogonal pilots and forms an LS estimate. It runs the estimator and the training loss, then checks that gradients are finite. Both the input and output shapes are `(1, 4, 8, 4, 2)`. The printed loss comes from random weights on this toy example.

## Citation

```bibtex
@inproceedings{lin2026stfa,
  author    = {Jiaming Lin},
  title     = {{STFA-ResNet}: Joint Spatiotemporal--Frequency Channel Estimation for High-Mobility {MIMO-OFDM} Systems},
  booktitle = {2026 IEEE Global Communications Conference (GLOBECOM)},
  year      = {2026}
}
```
