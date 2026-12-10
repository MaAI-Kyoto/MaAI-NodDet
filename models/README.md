# models

Put the trained models here (or set `MAAI_NODDET_MODEL_DIR`). Without them, they are downloaded from
[maai-kyoto/nod_det_jp](https://huggingface.co/maai-kyoto/nod_det_jp) on first use.

```
models/nod_det_offline_mimi_state_dict_jp_25hz_60000msec.pt   # offline detector (annotation)
models/nod_det_online_mimi_state_dict_jp_25hz_8000msec.pt     # online (causal) detector (real time)
```

The model files are not part of the git repository.
