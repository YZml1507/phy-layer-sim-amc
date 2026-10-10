# Changelog

## Unreleased

### Breaking
- `ofdm_rx` 不再返回 `"metric"` 键，也不再内部计算 Schmidl-Cox。需要定时度量的调用方请直接调用 `schmidl_cox(rx_waveform, n_fft)`。(`exp04_ofdm_link.py` 已同步更新)

### Changed
- `Modem`: LLR 计算的 Gray/比特级 mask 按位宽缓存，输出与之前逐位一致（4/16/64-QAM 已验证）。
