**Selected hyper-parameters**

| Method | Target | k | Setting | Inner AP | At grid edge |
|---|---|---|---|---|---|
| LR-global | M01 | 0 | C = 1 × 10^−3^ | 0.358 | – |
| LR-global | M02 | 0 | C = 3 × 10^−5^ | 0.424 | – |
| LR-global | M03 | 0 | C = 3 × 10^−5^ | 0.342 | – |
| CORAL | M01 | 0 | C = 3 × 10^−4^, α = 1 | 0.484 | α, upper (natural limit) |
| CORAL | M02 | 0 | C = 1 × 10^−6^, α = 0.01 | 0.544 | α, lower; C, lower |
| CORAL | M03 | 0 | C = 3 × 10^−5^, α = 0.3 | 0.420 | – |
| CORAL | M01 | 1 | C = 3 × 10^−4^, α = 1 | 0.496 | α, upper (natural limit) |
| CORAL | M02 | 1 | C = 3 × 10^−6^, α = 0.01 | 0.593 | α, lower |
| CORAL | M03 | 1 | C = 3 × 10^−7^, α = 0.1 | 0.564 | C, lower |
| CORAL | M01 | 3 | C = 3 × 10^−4^, α = 1 | 0.491 | α, upper (natural limit) |
| CORAL | M02 | 3 | C = 3 × 10^−6^, α = 0.01 | 0.623 | α, lower |
| CORAL | M03 | 3 | C = 1 × 10^−6^, α = 0.01 | 0.609 | α, lower; C, lower |
| CORAL | M01 | 5 | C = 3 × 10^−4^, α = 1 | 0.496 | α, upper (natural limit) |
| CORAL | M02 | 5 | C = 1 × 10^−5^, α = 0.01 | 0.647 | α, lower |
| CORAL | M03 | 5 | C = 1 × 10^−6^, α = 0.01 | 0.642 | α, lower; C, lower |
| CORAL | M01 | 10 | C = 3 × 10^−4^, α = 1 | 0.515 | α, upper (natural limit) |
| CORAL | M02 | 10 | C = 1 × 10^−6^, α = 0.01 | 0.690 | α, lower; C, lower |
| CORAL | M03 | 10 | C = 1 × 10^−6^, α = 0.01 | 0.659 | α, lower; C, lower |
| MLP | M01 | 3 | epochs = 3 | 0.375 | epochs, lower |
| MLP | M02 | 3 | epochs = 12 | 0.482 | – |
| MLP | M03 | 3 | epochs = 12 | 0.428 | – |
| DANN | M01 | 3 | λ = 1, epochs = 24 | 0.265 | λ, upper; epochs, upper |
| DANN | M02 | 3 | λ = 1, epochs = 24 | 0.418 | λ, upper; epochs, upper |
| DANN | M03 | 3 | λ = 0.3, epochs = 12 | 0.478 | – |
| Ours-A | M01 | 0 | C = 1 × 10^−4^ | 0.472 | – |
| Ours-A | M02 | 0 | C = 1 × 10^−5^ | 0.600 | – |
| Ours-A | M03 | 0 | C = 1 × 10^−4^ | 0.368 | – |
| Ours-A | M01 | 1 | C = 1 × 10^−4^ | 0.341 | – |
| Ours-A | M02 | 1 | C = 3 × 10^−7^ | 0.523 | C, lower |
| Ours-A | M03 | 1 | C = 3 × 10^−5^ | 0.340 | – |
| Ours-A | M01 | 3 | C = 1 × 10^−4^ | 0.553 | – |
| Ours-A | M02 | 3 | C = 3 × 10^−6^ | 0.616 | – |
| Ours-A | M03 | 3 | C = 1 × 10^−2^ | 0.379 | C, upper |
| Ours-A | M01 | 5 | C = 1 × 10^−4^ | 0.569 | – |
| Ours-A | M02 | 5 | C = 3 × 10^−6^ | 0.659 | – |
| Ours-A | M03 | 5 | C = 3 × 10^−3^ | 0.464 | – |
| Ours-A | M01 | 10 | C = 1 × 10^−4^ | 0.596 | – |
| Ours-A | M02 | 10 | C = 3 × 10^−6^ | 0.721 | – |
| Ours-A | M03 | 10 | C = 3 × 10^−3^ | 0.503 | – |
| Ours-B | M01 | 0 | C = 1 × 10^−4^ | 0.472 | – |
| Ours-B | M02 | 0 | C = 1 × 10^−5^ | 0.600 | – |
| Ours-B | M03 | 0 | C = 1 × 10^−4^ | 0.368 | – |
| Ours-B | M01 | 1 | C = 1 × 10^−4^ | 0.481 | – |
| Ours-B | M02 | 1 | C = 3 × 10^−6^ | 0.659 | – |
| Ours-B | M03 | 1 | C = 3 × 10^−4^ | 0.370 | – |
| Ours-B | M01 | 3 | C = 1 × 10^−4^ | 0.572 | – |
| Ours-B | M02 | 3 | C = 3 × 10^−6^ | 0.692 | – |
| Ours-B | M03 | 3 | C = 1 × 10^−4^ | 0.397 | – |
| Ours-B | M01 | 5 | C = 1 × 10^−4^ | 0.577 | – |
| Ours-B | M02 | 5 | C = 3 × 10^−6^ | 0.716 | – |
| Ours-B | M03 | 5 | C = 3 × 10^−4^ | 0.455 | – |
| Ours-B | M01 | 10 | C = 1 × 10^−4^ | 0.597 | – |
| Ours-B | M02 | 10 | C = 3 × 10^−6^ | 0.727 | – |
| Ours-B | M03 | 10 | C = 3 × 10^−4^ | 0.489 | – |
