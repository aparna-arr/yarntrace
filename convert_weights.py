"""Re-save an old-format checkpoint, allowing only tensor-building names while unpickling."""
import sys, pickle, types, torch
OK = {('collections', 'OrderedDict'), ('torch._utils', '_rebuild_tensor_v2'), ('torch._utils', '_rebuild_parameter')}
class U(pickle.Unpickler):
    def find_class(s, m, n):
        if (m, n) in OK or (m == 'torch' and n.endswith('Storage')): return super().find_class(m, n)
        raise pickle.UnpicklingError(f'blocked {m}.{n}')
safe = types.ModuleType('safe'); safe.Unpickler = U; safe.load = lambda f, **k: U(f, **k).load()
torch.save(dict(torch.load(sys.argv[1], map_location='cpu', weights_only=False, pickle_module=safe)), sys.argv[2])
