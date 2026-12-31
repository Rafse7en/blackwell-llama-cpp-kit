"""Managed Blackwell sm_120a llama-server.exe engine + GGUF metadata reader + unified Debugger for White Rabbit.

Turns White Rabbit Agent Matrix into a full LM-Studio-style loader & model picker
backed directly by the custom CUDA 13.5 sm_120a-real llama-server.exe build.
"""
import atexit
import collections
import json
import os
import re
import shlex
import struct
import subprocess
import threading
import time
from pathlib import Path
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / 'data'
ENGINE_SETTINGS_PATH = DATA_DIR / 'engine_settings.json'
DEBUG_LOG_PATH = DATA_DIR / 'debug.log'

DEFAULT_LLAMA_BIN = str(ROOT.parent / 'build' / 'bin' / 'llama-server.exe')
DEFAULT_MODELS_DIRS = [str(Path.home() / '.lmstudio' / 'models')]
DEFAULT_LLAMA_PORT = 8080

DEFAULT_PARAMS = {
    'context_mode': 'preset',       # 'max' (-c 0) | 'preset' | 'custom'
    'context_length': 8192,         # 0 when context_mode == 'max'
    'gpu_layers': 99,               # 99 = all layers on GPU
    'cpu_threads': 0,               # 0 = Auto (-1)
    'batch_size': 2048,
    'ubatch_size': 512,
    'parallel': 1,                  # Max Concurrent Predictions (-np)
    'kv_unified': True,             # Unified KV Cache (-kvu / -no-kvu)
    'ctx_checkpoints': 32,          # Context Checkpoints (-ctxcp), 0 = default
    'reasoning_budget': -1,         # -1 = unrestricted, 0 = off, >0 = token cap
    'reasoning_budget_message': '', # --reasoning-budget-message
    'rope_scaling': 'auto',         # auto | none | linear | yarn
    'rope_freq_base_enabled': False,
    'rope_freq_base': 0.0,
    'rope_freq_scale_enabled': False,
    'rope_freq_scale': 0.0,
    'yarn_orig_ctx': 0,
    'yarn_ext_factor': -1.0,
    'yarn_attn_factor': -1.0,
    'yarn_beta_fast': -1.0,
    'yarn_beta_slow': -1.0,
    'kv_offload': True,             # Offload KV Cache to GPU Memory (-kvo / -nkvo)
    'load_mode': 'auto',            # auto | mmap | mlock | mmap+mlock
    'seed_enabled': False,
    'seed': -1,
    'num_experts': 0,               # 0 = model default; >0 overrides <arch>.expert_used_count
    'n_cpu_moe': 0,                 # -ncmoe N (force first N MoE layers to CPU)
    'moe_cache_mib': 0,             # --moe-cache-mib N
    'spec_mode': 'off',             # off | draft | ngram-mod | ngram-cache
    'use_draft': False,             # legacy alias kept synced with spec_mode == 'draft'
    'draft_path': '',
    'use_mmproj': False,
    'mmproj_path': '',
    'chat_template_mode': 'default',  # default | jinja_off | custom
    'chat_template': '',
    'flash_attn': 'on',             # auto | on | off (also accepts bool)
    'kv_cache_k_enabled': False,
    'kv_cache_k': 'f16',
    'kv_cache_v_enabled': False,
    'kv_cache_v': 'f16',
    'extra_args_enabled': False,
    'extra_args': '',
}

QUANT_RE = re.compile(
    r'(?:^|[-_.])((?:IQ[1-4]_(?:XXS|XS|S|M|NL)|Q[2-8]_(?:K(?:_(?:XL|L|M|S))?|0|1)|BF16|F16|F32|MXFP4|NVFP4))(?:[-_.]|$)',
    re.I,
)
AUX_MODEL_RE = re.compile(r'(mmproj|dflash|dspark|\bdraft\b|^mtp[-_])', re.I)
MMPROJ_RE = re.compile(r'mmproj', re.I)
DRAFT_RE = re.compile(r'(dflash|dspark|\bdraft\b)', re.I)

# ---- Pure-Python fast GGUF header metadata reader (~2 ms/file) --------------
_GGUF_META_CACHE = {}
_GGUF_SCALAR_SIZES = {
    0: (1, '<B'),   # UINT8
    1: (1, '<b'),   # INT8
    2: (2, '<H'),   # UINT16
    3: (2, '<h'),   # INT16
    4: (4, '<I'),   # UINT32
    5: (4, '<i'),   # INT32
    6: (4, '<f'),   # FLOAT32
    7: (1, '<?'),   # BOOL
    10: (8, '<Q'),  # UINT64
    11: (8, '<q'),  # INT64
    12: (8, '<d'),  # FLOAT64
}


def _read_gguf_str(f):
    raw = f.read(8)
    if len(raw) < 8:
        raise EOFError
    n = struct.unpack('<Q', raw)[0]
    if n > 2_000_000:
        f.seek(n, os.SEEK_CUR)
        return ''
    return f.read(n).decode('utf-8', errors='replace')


def _skip_gguf_val(f, vtype):
    if vtype in _GGUF_SCALAR_SIZES:
        f.seek(_GGUF_SCALAR_SIZES[vtype][0], os.SEEK_CUR)
    elif vtype == 8:  # STRING
        raw = f.read(8)
        n = struct.unpack('<Q', raw)[0]
        f.seek(n, os.SEEK_CUR)
    elif vtype == 9:  # ARRAY
        raw = f.read(12)
        elem_type, count = struct.unpack('<IQ', raw)
        if elem_type in _GGUF_SCALAR_SIZES:
            f.seek(_GGUF_SCALAR_SIZES[elem_type][0] * count, os.SEEK_CUR)
        else:
            for _ in range(count):
                _skip_gguf_val(f, elem_type)
    else:
        raise ValueError('Unknown GGUF type %s' % vtype)


def _read_gguf_val(f, vtype):
    if vtype in _GGUF_SCALAR_SIZES:
        sz, fmt = _GGUF_SCALAR_SIZES[vtype]
        return struct.unpack(fmt, f.read(sz))[0]
    if vtype == 8:
        return _read_gguf_str(f)
    _skip_gguf_val(f, vtype)
    return None


def read_gguf_meta(path):
    """Read key architectural metadata from a GGUF header without loading tensors."""
    p = Path(path)
    try:
        st = p.stat()
        cache_key = (str(p).lower(), st.st_mtime_ns, st.st_size)
    except OSError:
        return {}
    if cache_key in _GGUF_META_CACHE:
        return _GGUF_META_CACHE[cache_key]

    meta = {}
    wanted_suffixes = (
        'general.architecture',
        '.context_length',
        '.block_count',
        '.embedding_length',
        '.attention.head_count',
        '.attention.head_count_kv',
        '.attention.key_length',
        '.attention.value_length',
        '.expert_count',
        '.expert_used_count',
        '.rope.freq_base',
    )
    try:
        with open(p, 'rb') as f:
            if f.read(4) != b'GGUF':
                return {}
            version = struct.unpack('<I', f.read(4))[0]
            if version < 2:
                return {}
            _tensor_count, kv_count = struct.unpack('<QQ', f.read(16))
            raw_kv = {}
            for _ in range(min(kv_count, 2000)):
                k = _read_gguf_str(f)
                vtype = struct.unpack('<I', f.read(4))[0]
                if k == 'general.architecture' or any(k.endswith(suf) for suf in wanted_suffixes[1:]):
                    val = _read_gguf_val(f, vtype)
                    if val is not None:
                        raw_kv[k] = val
                else:
                    _skip_gguf_val(f, vtype)
            arch = str(raw_kv.get('general.architecture') or '')
            meta['arch'] = arch
            if arch:
                def get_int(suf):
                    v = raw_kv.get(arch + suf)
                    return int(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else None

                def get_float(suf):
                    v = raw_kv.get(arch + suf)
                    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else None

                meta['maxContext'] = get_int('.context_length')
                meta['blockCount'] = get_int('.block_count')
                meta['embeddingLength'] = get_int('.embedding_length')
                meta['headCount'] = get_int('.attention.head_count')
                meta['headCountKV'] = get_int('.attention.head_count_kv') or meta['headCount']
                key_len = get_int('.attention.key_length')
                val_len = get_int('.attention.value_length')
                if not key_len and meta['embeddingLength'] and meta['headCount']:
                    key_len = meta['embeddingLength'] // meta['headCount']
                meta['headDimK'] = key_len or 128
                meta['headDimV'] = val_len or meta['headDimK']
                meta['expertCount'] = get_int('.expert_count') or 0
                meta['expertUsedCount'] = get_int('.expert_used_count') or 0
                meta['ropeFreqBase'] = get_float('.rope.freq_base')
    except Exception:
        pass

    _GGUF_META_CACHE[cache_key] = meta
    return meta


class DebugLogStore:
    """Thread-safe ring buffer + rotating file logger for engine, server, and browser logs."""

    def __init__(self, maxlen=2000, log_path=DEBUG_LOG_PATH):
        self._lock = threading.Lock()
        self._entries = collections.deque(maxlen=maxlen)
        self._next_id = 1
        self._log_path = Path(log_path)

    def add(self, source, level, message, detail=None):
        level = str(level or 'info').lower()
        if level not in ('error', 'warn', 'info', 'debug'):
            level = 'info'
        source = str(source or 'server').lower()
        text = str(message or '').strip()
        if not text:
            return None
        if len(text) > 4000:
            text = text[:4000] + '…'
        det = str(detail).strip()[:4000] if detail else ''
        now = time.strftime('%H:%M:%S')
        iso = time.strftime('%Y-%m-%dT%H:%M:%S')
        with self._lock:
            entry = {
                'id': self._next_id,
                'time': now,
                'iso': iso,
                'source': source,
                'level': level,
                'message': text,
                'detail': det,
            }
            self._next_id += 1
            self._entries.append(entry)
        self._append_file(entry)
        return entry

    def _append_file(self, entry):
        try:
            self._log_path.parent.mkdir(parents=True, exist_ok=True)
            if self._log_path.exists() and self._log_path.stat().st_size > 2_500_000:
                bak = self._log_path.with_name('debug.log.1')
                try:
                    os.replace(self._log_path, bak)
                except OSError:
                    pass
            line = '[%s] [%s] [%s] %s' % (
                entry['iso'],
                entry['level'].upper(),
                entry['source'],
                entry['message'],
            )
            if entry['detail']:
                line += ' | ' + entry['detail'].replace('\n', ' ')
            with open(self._log_path, 'a', encoding='utf-8', errors='replace') as fh:
                fh.write(line + '\n')
        except OSError:
            pass

    def list(self, source=None, level=None, q=None, since_id=0, limit=300):
        src = source.lower() if source and source != 'all' else None
        lvl = level.lower() if level and level != 'all' else None
        needle = (q or '').strip().lower()
        with self._lock:
            items = list(self._entries)
            err_total = sum(1 for e in items if e['level'] == 'error')
            warn_total = sum(1 for e in items if e['level'] == 'warn')
            last_id = self._next_id - 1
        if since_id:
            items = [e for e in items if e['id'] > since_id]
        if src:
            items = [e for e in items if e['source'] == src]
        if lvl:
            items = [e for e in items if e['level'] == lvl]
        if needle:
            items = [
                e for e in items
                if needle in e['message'].lower() or needle in e['detail'].lower() or needle in e['source'].lower()
            ]
        if limit and len(items) > limit:
            items = items[-limit:]
        return {
            'entries': items,
            'lastId': last_id,
            'counts': {
                'total': len(self._entries),
                'errors': err_total,
                'warnings': warn_total,
            },
        }

    def clear(self):
        with self._lock:
            self._entries.clear()
        self.add('engine', 'info', 'Debug log cleared.')


LOGS = DebugLogStore()


def _classify_llama_line(line):
    low = line.lower()
    if any(k in low for k in ('error:', 'failed', 'cuda error', 'out of memory', 'assert', 'exception', 'invalid argument', 'cannot open', 'trap')):
        return 'error'
    if any(k in low for k in ('warn', 'warning', 'deprecated', 'fallback')):
        return 'warn'
    return 'info'


def _clean_quant(name):
    m = QUANT_RE.search(name)
    return m.group(1).upper() if m else 'GGUF'


def scan_gguf_models(dirs=None):
    """Scan configured directories for primary .gguf models, read GGUF header metadata, and auto-pair drafts/mmproj."""
    roots = dirs or DEFAULT_MODELS_DIRS
    by_dir = collections.defaultdict(list)
    seen = set()
    for d in roots:
        base = Path(d)
        if not base.is_dir():
            continue
        for root, _, files in os.walk(base):
            for f in files:
                if not f.lower().endswith('.gguf'):
                    continue
                full = Path(root) / f
                key = str(full).lower()
                if key in seen:
                    continue
                seen.add(key)
                try:
                    sz = full.stat().st_size
                except OSError:
                    continue
                by_dir[Path(root)].append((full, sz))

    models = []
    for folder, items in by_dir.items():
        mmprojs = [(p, sz) for p, sz in items if MMPROJ_RE.search(p.name)]
        drafts = [(p, sz) for p, sz in items if DRAFT_RE.search(p.name) and not MMPROJ_RE.search(p.name)]
        primaries = [(p, sz) for p, sz in items if not AUX_MODEL_RE.search(p.name)]
        mmprojs.sort(key=lambda x: x[1], reverse=True)
        drafts.sort(key=lambda x: x[1], reverse=True)

        for p, sz in primaries:
            if sz < 100 * 1024 * 1024 and len(primaries) > 1:
                continue
            stem = p.stem
            paired_draft = drafts[0][0] if drafts else None
            paired_mmproj = mmprojs[0][0] if mmprojs else None
            meta = read_gguf_meta(p)
            models.append({
                'id': stem,
                'key': str(p),
                'path': str(p),
                'filename': p.name,
                'displayName': stem,
                'folder': folder.name,
                'sizeBytes': sz,
                'sizeGiB': round(sz / (1024 ** 3), 2),
                'quant': _clean_quant(p.name),
                'draftPath': str(paired_draft) if paired_draft else '',
                'draftName': paired_draft.name if paired_draft else '',
                'draftOptions': [{'path': str(dp), 'name': dp.name, 'sizeGiB': round(dsz / (1024 ** 3), 2)} for dp, dsz in drafts],
                'mmprojPath': str(paired_mmproj) if paired_mmproj else '',
                'mmprojName': paired_mmproj.name if paired_mmproj else '',
                'mmprojSizeGiB': round(mmprojs[0][1] / (1024 ** 3), 2) if mmprojs else 0.0,
                'hasDraft': bool(paired_draft),
                'hasVision': bool(paired_mmproj),
                'arch': meta.get('arch') or '',
                'maxContext': meta.get('maxContext'),
                'blockCount': meta.get('blockCount'),
                'headCountKV': meta.get('headCountKV'),
                'headDimK': meta.get('headDimK'),
                'headDimV': meta.get('headDimV'),
                'expertCount': meta.get('expertCount') or 0,
                'expertUsedCount': meta.get('expertUsedCount') or 0,
                'ropeFreqBase': meta.get('ropeFreqBase'),
            })

    models.sort(key=lambda m: (m['folder'].lower(), m['displayName'].lower()))
    return models


class LlamaEngine:
    """Supervises our custom Blackwell sm_120a llama-server.exe process."""

    def __init__(self, settings_dict=None):
        self._lock = threading.RLock()
        self._proc = None
        self._reader_thread = None
        self._state = 'stopped'  # stopped | loading | ready | error
        self._last_error = ''
        self._loaded_model = None
        self._active_params = dict(DEFAULT_PARAMS)
        self._effective_context = None
        self._started_at = 0.0
        self._gpu_cache = (0.0, None)
        self._nv_err_cache = (0.0, 0)
        self._cfg = settings_dict or {}
        self.bin_path = str(self._cfg.get('llama_server_bin') or DEFAULT_LLAMA_BIN)
        self.port = int(self._cfg.get('llama_server_port') or DEFAULT_LLAMA_PORT)
        self.models_dirs = list(self._cfg.get('models_dirs') or DEFAULT_MODELS_DIRS)
        self.local_backend = str(self._cfg.get('local_backend') or 'llama_cpp')
        self.auto_load_last = True
        self.last_model_path = ''
        self.saved_params = dict(DEFAULT_PARAMS)
        self.model_presets = {}  # lower(path) -> saved params dict
        self._load_persisted()
        atexit.register(self.shutdown)

    @property
    def base_url(self):
        return 'http://127.0.0.1:%d' % self.port

    def _load_persisted(self):
        try:
            if ENGINE_SETTINGS_PATH.is_file():
                data = json.loads(ENGINE_SETTINGS_PATH.read_text(encoding='utf-8-sig'))
                if isinstance(data, dict):
                    if isinstance(data.get('last_model_path'), str):
                        self.last_model_path = data['last_model_path']
                    if isinstance(data.get('auto_load_last'), bool):
                        self.auto_load_last = data['auto_load_last']
                    if data.get('local_backend') in ('llama_cpp', 'lm_studio'):
                        self.local_backend = data['local_backend']
                    if isinstance(data.get('models_dirs'), list) and data['models_dirs']:
                        self.models_dirs = [str(x) for x in data['models_dirs'] if isinstance(x, str) and x.strip()]
                    if isinstance(data.get('params'), dict):
                        merged = dict(DEFAULT_PARAMS)
                        merged.update(data['params'])
                        self.saved_params = merged
                    if isinstance(data.get('model_presets'), dict):
                        self.model_presets = {str(k).lower(): v for k, v in data['model_presets'].items() if isinstance(v, dict)}
        except Exception as e:
            LOGS.add('engine', 'warn', 'Could not read engine_settings.json: ' + str(e))

    def _save_persisted(self):
        try:
            DATA_DIR.mkdir(parents=True, exist_ok=True)
            payload = {
                'last_model_path': self.last_model_path,
                'auto_load_last': self.auto_load_last,
                'local_backend': self.local_backend,
                'models_dirs': self.models_dirs,
                'params': self.saved_params,
                'model_presets': self.model_presets,
            }
            ENGINE_SETTINGS_PATH.write_text(json.dumps(payload, indent=2), encoding='utf-8')
        except OSError as e:
            LOGS.add('engine', 'warn', 'Could not save engine_settings.json: ' + str(e))

    def update_config(self, updates):
        if not isinstance(updates, dict):
            raise ValueError('Config updates must be a JSON object.')
        with self._lock:
            if 'auto_load_last' in updates:
                self.auto_load_last = bool(updates['auto_load_last'])
            if 'local_backend' in updates and updates['local_backend'] in ('llama_cpp', 'lm_studio'):
                self.local_backend = updates['local_backend']
                LOGS.add('engine', 'info', 'Switched active local backend to: ' + self.local_backend)
            if 'models_dirs' in updates and isinstance(updates['models_dirs'], list):
                cleaned = [str(x).strip() for x in updates['models_dirs'] if isinstance(x, str) and x.strip()]
                if cleaned:
                    self.models_dirs = cleaned
            self._save_persisted()
        return self.status()

    def _probe_health(self, timeout=1.5):
        try:
            with urlopen(Request(self.base_url + '/health'), timeout=timeout) as r:
                data = json.loads(r.read(100_000) or b'{}')
                return data.get('status') == 'ok'
        except Exception:
            return False

    def _probe_server_props(self):
        """Read actual runtime n_ctx from llama-server /props once ready (especially useful when -c 0 Max is used)."""
        try:
            with urlopen(Request(self.base_url + '/props'), timeout=2) as r:
                data = json.loads(r.read(200_000) or b'{}')
                dgs = data.get('default_generation_settings') or {}
                n_ctx = dgs.get('n_ctx') or data.get('n_ctx')
                if isinstance(n_ctx, int) and n_ctx > 0:
                    return n_ctx
        except Exception:
            pass
        return None

    def _check_alive_locked(self):
        if self._proc is not None and self._proc.poll() is not None:
            rc = self._proc.returncode
            self._proc = None
            if self._state in ('ready', 'loading'):
                self._state = 'error'
                self._last_error = 'llama-server.exe exited unexpectedly (code %s). Check Debugger logs.' % rc
                LOGS.add('engine', 'error', self._last_error)
            self._loaded_model = None
            self._effective_context = None

    def _stream_output(self, proc):
        try:
            for raw_line in iter(proc.stdout.readline, ''):
                if not raw_line:
                    break
                line = raw_line.rstrip('\r\n')
                if not line:
                    continue
                lvl = _classify_llama_line(line)
                LOGS.add('llama', lvl, line)
                if lvl == 'error':
                    with self._lock:
                        if self._proc is proc:
                            self._last_error = line
        except Exception as e:
            LOGS.add('engine', 'warn', 'Log reader stopped: ' + str(e))

    def _sanitize_params(self, raw_params, model_meta):
        p = dict(DEFAULT_PARAMS)
        if isinstance(raw_params, dict):
            p.update(raw_params)

        # Context length: 'max' or 0 -> -c 0 (native GGUF max!)
        ctx_mode = str(p.get('context_mode') or 'preset').lower()
        raw_ctx = p.get('context_length')
        if ctx_mode == 'max' or raw_ctx == 0 or str(raw_ctx).lower() == 'max':
            ctx_mode = 'max'
            ctx = 0
        else:
            ctx = max(512, min(1_048_576, int(raw_ctx or 8192)))
            if ctx_mode not in ('preset', 'custom'):
                ctx_mode = 'preset'

        ngl = max(0, min(999, int(p.get('gpu_layers') if p.get('gpu_layers') is not None else 99)))
        cpu_threads = max(0, min(128, int(p.get('cpu_threads') or 0)))
        batch = max(64, min(16384, int(p.get('batch_size') or 2048)))
        ubatch = max(64, min(batch, int(p.get('ubatch_size') or 512)))
        parallel = max(1, min(16, int(p.get('parallel') or 1)))
        kv_unified = bool(p.get('kv_unified', True))
        ctx_checkpoints = max(0, min(512, int(p.get('ctx_checkpoints') if p.get('ctx_checkpoints') is not None else 32)))

        try:
            r_budget = int(p.get('reasoning_budget') if p.get('reasoning_budget') is not None else -1)
        except (ValueError, TypeError):
            r_budget = -1
        r_budget_msg = str(p.get('reasoning_budget_message') or '').strip()[:300]

        rope_scaling = str(p.get('rope_scaling') or 'auto').lower()
        if rope_scaling not in ('auto', 'none', 'linear', 'yarn'):
            rope_scaling = 'auto'
        rope_fb_on = bool(p.get('rope_freq_base_enabled', False))
        try:
            rope_fb = float(p.get('rope_freq_base') or 0.0)
        except (ValueError, TypeError):
            rope_fb = 0.0
        rope_fs_on = bool(p.get('rope_freq_scale_enabled', False))
        try:
            rope_fs = float(p.get('rope_freq_scale') or 0.0)
        except (ValueError, TypeError):
            rope_fs = 0.0

        def _f(key, default=-1.0):
            try:
                return float(p.get(key) if p.get(key) not in (None, '') else default)
            except (ValueError, TypeError):
                return default

        yarn_orig = max(0, int(p.get('yarn_orig_ctx') or 0))
        yarn_ext = _f('yarn_ext_factor', -1.0)
        yarn_attn = _f('yarn_attn_factor', -1.0)
        yarn_bf = _f('yarn_beta_fast', -1.0)
        yarn_bs = _f('yarn_beta_slow', -1.0)

        kv_offload = bool(p.get('kv_offload', True))
        load_mode = str(p.get('load_mode') or 'auto').lower()
        if load_mode not in ('auto', 'mmap', 'mlock', 'mmap+mlock'):
            load_mode = 'auto'

        seed_on = bool(p.get('seed_enabled', False))
        try:
            seed_val = int(p.get('seed') if p.get('seed') is not None else -1)
        except (ValueError, TypeError):
            seed_val = -1

        num_experts = max(0, min(256, int(p.get('num_experts') or 0)))
        n_cpu_moe = max(0, min(256, int(p.get('n_cpu_moe') or 0)))
        moe_cache_mib = max(0, min(65536, int(p.get('moe_cache_mib') or 0)))

        # Speculative decoding mode
        spec_mode = str(p.get('spec_mode') or '').lower()
        if spec_mode not in ('off', 'draft', 'ngram-mod', 'ngram-cache'):
            spec_mode = 'draft' if p.get('use_draft') else 'off'
        draft_path = str(p.get('draft_path') or (model_meta.get('draftPath') if model_meta else '') or '').strip()
        if spec_mode == 'draft' and (not draft_path or not Path(draft_path).is_file()):
            spec_mode = 'off'
            draft_path = ''
        use_draft = spec_mode == 'draft'

        use_mmproj = bool(p.get('use_mmproj', False))
        mmproj_path = str(p.get('mmproj_path') or (model_meta.get('mmprojPath') if model_meta else '') or '').strip()
        if not mmproj_path or not Path(mmproj_path).is_file():
            use_mmproj = False
            mmproj_path = ''

        ct_mode = str(p.get('chat_template_mode') or 'default').lower()
        if ct_mode not in ('default', 'jinja_off', 'custom'):
            ct_mode = 'default'
        ct_val = str(p.get('chat_template') or '').strip()[:200]

        fa_raw = p.get('flash_attn', 'on')
        if isinstance(fa_raw, bool):
            fa = 'on' if fa_raw else 'off'
        else:
            fa = str(fa_raw or 'on').lower()
            if fa not in ('auto', 'on', 'off'):
                fa = 'on'

        valid_kv = ('f16', 'bf16', 'q8_0', 'q4_0', 'q4_1', 'q5_0', 'q5_1')
        kv_k_on = bool(p.get('kv_cache_k_enabled', False))
        kv_k = str(p.get('kv_cache_k') or 'f16').lower()
        if kv_k not in valid_kv:
            kv_k = 'f16'
        if kv_k != 'f16' and 'kv_cache_k_enabled' not in (raw_params or {}):
            kv_k_on = True
        kv_v_on = bool(p.get('kv_cache_v_enabled', False))
        kv_v = str(p.get('kv_cache_v') or 'f16').lower()
        if kv_v not in valid_kv:
            kv_v = 'f16'
        if kv_v != 'f16' and 'kv_cache_v_enabled' not in (raw_params or {}):
            kv_v_on = True

        extra_on = bool(p.get('extra_args_enabled', False))
        extra = str(p.get('extra_args') or '').strip()[:600]
        if extra and 'extra_args_enabled' not in (raw_params or {}):
            extra_on = True

        return {
            'context_mode': ctx_mode,
            'context_length': ctx,
            'gpu_layers': ngl,
            'cpu_threads': cpu_threads,
            'batch_size': batch,
            'ubatch_size': ubatch,
            'parallel': parallel,
            'kv_unified': kv_unified,
            'ctx_checkpoints': ctx_checkpoints,
            'reasoning_budget': r_budget,
            'reasoning_budget_message': r_budget_msg,
            'rope_scaling': rope_scaling,
            'rope_freq_base_enabled': rope_fb_on,
            'rope_freq_base': rope_fb,
            'rope_freq_scale_enabled': rope_fs_on,
            'rope_freq_scale': rope_fs,
            'yarn_orig_ctx': yarn_orig,
            'yarn_ext_factor': yarn_ext,
            'yarn_attn_factor': yarn_attn,
            'yarn_beta_fast': yarn_bf,
            'yarn_beta_slow': yarn_bs,
            'kv_offload': kv_offload,
            'load_mode': load_mode,
            'seed_enabled': seed_on,
            'seed': seed_val,
            'num_experts': num_experts,
            'n_cpu_moe': n_cpu_moe,
            'moe_cache_mib': moe_cache_mib,
            'spec_mode': spec_mode,
            'use_draft': use_draft,
            'draft_path': draft_path,
            'use_mmproj': use_mmproj,
            'mmproj_path': mmproj_path,
            'chat_template_mode': ct_mode,
            'chat_template': ct_val,
            'flash_attn': fa,
            'kv_cache_k_enabled': kv_k_on,
            'kv_cache_k': kv_k,
            'kv_cache_v_enabled': kv_v_on,
            'kv_cache_v': kv_v,
            'extra_args_enabled': extra_on,
            'extra_args': extra,
        }

    def unload(self, silent=False):
        with self._lock:
            proc = self._proc
            self._proc = None
            was_model = self._loaded_model['id'] if self._loaded_model else None
            self._loaded_model = None
            self._effective_context = None
            self._state = 'stopped'
            self._started_at = 0.0
        if proc is not None:
            try:
                proc.terminate()
                try:
                    proc.wait(timeout=6)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=4)
            except Exception as e:
                LOGS.add('engine', 'warn', 'Error stopping llama-server.exe: ' + str(e))
            if not silent:
                LOGS.add('engine', 'info', 'Unloaded model' + (f' ({was_model})' if was_model else '') + ' and freed VRAM.')
        return self.status()

    def load(self, model_path_or_id, params=None, remember_for_model=False, wait=True, timeout_sec=180):
        bin_file = Path(self.bin_path)
        if not bin_file.is_file():
            msg = 'Custom llama-server.exe not found at: ' + str(bin_file)
            LOGS.add('engine', 'error', msg)
            raise FileNotFoundError(msg)

        all_models = scan_gguf_models(self.models_dirs)
        target = None
        needle = str(model_path_or_id or '').strip()
        for m in all_models:
            if m['path'].lower() == needle.lower() or m['id'].lower() == needle.lower() or m['filename'].lower() == needle.lower():
                target = m
                break
        if target is None:
            p = Path(needle)
            if p.is_file() and p.suffix.lower() == '.gguf':
                meta = read_gguf_meta(p)
                target = {
                    'id': p.stem,
                    'key': str(p),
                    'path': str(p),
                    'filename': p.name,
                    'displayName': p.stem,
                    'folder': p.parent.name,
                    'sizeBytes': p.stat().st_size,
                    'sizeGiB': round(p.stat().st_size / (1024 ** 3), 2),
                    'quant': _clean_quant(p.name),
                    'draftPath': '',
                    'draftName': '',
                    'mmprojPath': '',
                    'mmprojName': '',
                    'hasDraft': False,
                    'hasVision': False,
                    'arch': meta.get('arch') or '',
                    'maxContext': meta.get('maxContext'),
                    'blockCount': meta.get('blockCount'),
                    'expertCount': meta.get('expertCount') or 0,
                    'expertUsedCount': meta.get('expertUsedCount') or 0,
                }
            else:
                msg = 'Model not found: ' + needle
                LOGS.add('engine', 'error', msg)
                raise FileNotFoundError(msg)

        clean_params = self._sanitize_params(params, target)

        # Stop any existing server first
        self.unload(silent=True)
        time.sleep(0.3)

        cmd = [
            str(bin_file),
            '-m', target['path'],
            '-ngl', str(clean_params['gpu_layers']),
            '-fa', clean_params['flash_attn'],
            '-c', str(clean_params['context_length']),  # 0 = native model Max!
            '-b', str(clean_params['batch_size']),
            '-ub', str(clean_params['ubatch_size']),
            '-np', str(clean_params['parallel']),
            '--host', '127.0.0.1',
            '--port', str(self.port),
            '--alias', target['id'],
            '--metrics',
        ]

        if clean_params['cpu_threads'] > 0:
            cmd.extend(['-t', str(clean_params['cpu_threads'])])
        if clean_params['kv_unified']:
            cmd.append('-kvu')
        else:
            cmd.append('-no-kvu')
        if clean_params['ctx_checkpoints'] > 0:
            cmd.extend(['-ctxcp', str(clean_params['ctx_checkpoints'])])
        if not clean_params['kv_offload']:
            cmd.append('-nkvo')
        if clean_params['load_mode'] != 'auto':
            cmd.extend(['-lm', clean_params['load_mode']])
        if clean_params['seed_enabled'] and clean_params['seed'] >= 0:
            cmd.extend(['-s', str(clean_params['seed'])])

        # Reasoning budget
        if clean_params['reasoning_budget'] >= 0:
            cmd.extend(['--reasoning-budget', str(clean_params['reasoning_budget'])])
        if clean_params['reasoning_budget_message']:
            cmd.extend(['--reasoning-budget-message', clean_params['reasoning_budget_message']])

        # RoPE & YaRN
        if clean_params['rope_scaling'] != 'auto':
            cmd.extend(['--rope-scaling', clean_params['rope_scaling']])
        if clean_params['rope_freq_base_enabled'] and clean_params['rope_freq_base'] > 0:
            cmd.extend(['--rope-freq-base', str(clean_params['rope_freq_base'])])
        if clean_params['rope_freq_scale_enabled'] and clean_params['rope_freq_scale'] > 0:
            cmd.extend(['--rope-freq-scale', str(clean_params['rope_freq_scale'])])
        if clean_params['rope_scaling'] == 'yarn':
            if clean_params['yarn_orig_ctx'] > 0:
                cmd.extend(['--yarn-orig-ctx', str(clean_params['yarn_orig_ctx'])])
            if clean_params['yarn_ext_factor'] >= 0:
                cmd.extend(['--yarn-ext-factor', str(clean_params['yarn_ext_factor'])])
            if clean_params['yarn_attn_factor'] >= 0:
                cmd.extend(['--yarn-attn-factor', str(clean_params['yarn_attn_factor'])])
            if clean_params['yarn_beta_fast'] >= 0:
                cmd.extend(['--yarn-beta-fast', str(clean_params['yarn_beta_fast'])])
            if clean_params['yarn_beta_slow'] >= 0:
                cmd.extend(['--yarn-beta-slow', str(clean_params['yarn_beta_slow'])])

        # MoE controls
        if clean_params['num_experts'] > 0 and target.get('arch') and target.get('expertCount'):
            cmd.extend(['--override-kv', f"{target['arch']}.expert_used_count=int:{clean_params['num_experts']}"])
        if clean_params['n_cpu_moe'] > 0:
            cmd.extend(['-ncmoe', str(clean_params['n_cpu_moe'])])
        if clean_params['moe_cache_mib'] > 0:
            cmd.extend(['--moe-cache-mib', str(clean_params['moe_cache_mib'])])

        # KV cache quantization (independent K & V)
        if clean_params['kv_cache_k_enabled'] and clean_params['kv_cache_k'] != 'f16':
            cmd.extend(['-ctk', clean_params['kv_cache_k']])
        if clean_params['kv_cache_v_enabled'] and clean_params['kv_cache_v'] != 'f16':
            cmd.extend(['-ctv', clean_params['kv_cache_v']])

        # Speculative decoding
        if clean_params['spec_mode'] == 'draft' and clean_params['draft_path']:
            cmd.extend(['-md', clean_params['draft_path'], '-ngld', '99'])
        elif clean_params['spec_mode'] in ('ngram-mod', 'ngram-cache'):
            cmd.extend(['--spec-type', clean_params['spec_mode']])

        # Vision projector
        if clean_params['use_mmproj'] and clean_params['mmproj_path']:
            cmd.extend(['--mmproj', clean_params['mmproj_path']])

        # Chat template
        if clean_params['chat_template_mode'] == 'jinja_off':
            cmd.append('--no-jinja')
        elif clean_params['chat_template_mode'] == 'custom' and clean_params['chat_template']:
            cmd.extend(['--chat-template', clean_params['chat_template']])

        # Extra CLI override
        if clean_params['extra_args_enabled'] and clean_params['extra_args']:
            try:
                cmd.extend(shlex.split(clean_params['extra_args'], posix=False))
            except ValueError as e:
                raise ValueError('Invalid extra CLI args: ' + str(e))

        with self._lock:
            self._state = 'loading'
            self._last_error = ''
            self._loaded_model = target
            self._active_params = clean_params
            self._effective_context = clean_params['context_length'] or target.get('maxContext') or None
            self._started_at = time.time()
            self.last_model_path = target['path']
            self.saved_params = dict(clean_params)
            if remember_for_model:
                self.model_presets[target['path'].lower()] = dict(clean_params)
            self.local_backend = 'llama_cpp'
            self._save_persisted()

        ctx_desc = 'MAX' if clean_params['context_length'] == 0 else str(clean_params['context_length'])
        LOGS.add(
            'engine',
            'info',
            f"Loading {target['displayName']} ({target['sizeGiB']} GiB, {target['quant']}, ctx={ctx_desc}) on Blackwell sm_120a...",
            ' '.join(cmd),
        )

        try:
            proc = subprocess.Popen(
                cmd,
                cwd=str(bin_file.parent),
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding='utf-8',
                errors='replace',
                bufsize=1,
                creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0),
            )
        except Exception as e:
            with self._lock:
                self._state = 'error'
                self._last_error = 'Failed to launch llama-server.exe: ' + str(e)
                self._loaded_model = None
            LOGS.add('engine', 'error', self._last_error)
            raise

        with self._lock:
            self._proc = proc

        t = threading.Thread(target=self._stream_output, args=(proc,), daemon=True)
        t.start()
        self._reader_thread = t

        if not wait:
            return self.status()

        deadline = time.time() + timeout_sec
        while time.time() < deadline:
            if proc.poll() is not None:
                rc = proc.returncode
                time.sleep(0.15)
                with self._lock:
                    err = self._last_error or f'llama-server.exe exited during load (code {rc})'
                    self._state = 'error'
                    self._proc = None
                    self._loaded_model = None
                    self._effective_context = None
                LOGS.add('engine', 'error', 'Model load failed: ' + err)
                raise RuntimeError(err)
            if self._probe_health(timeout=1.5):
                elapsed = time.time() - self._started_at
                actual_ctx = self._probe_server_props()
                with self._lock:
                    self._state = 'ready'
                    if actual_ctx:
                        self._effective_context = actual_ctx
                LOGS.add(
                    'engine',
                    'info',
                    f"Model READY in {elapsed:.1f}s: {target['displayName']} (ctx={self._effective_context or ctx_desc}, fa={clean_params['flash_attn']}"
                    + (f", spec={clean_params['spec_mode']}" if clean_params['spec_mode'] != 'off' else '')
                    + (f", rope={clean_params['rope_scaling']}" if clean_params['rope_scaling'] != 'auto' else '')
                    + (', Vision ON' if clean_params['use_mmproj'] else '')
                    + ')',
                )
                return self.status()
            time.sleep(0.35)

        self.unload(silent=True)
        err = f'Timed out after {timeout_sec}s waiting for llama-server.exe to become ready.'
        with self._lock:
            self._state = 'error'
            self._last_error = err
        LOGS.add('engine', 'error', err)
        raise TimeoutError(err)

    def auto_start_if_enabled(self):
        if self.local_backend != 'llama_cpp':
            return
        if not self.auto_load_last or not self.last_model_path:
            LOGS.add('engine', 'info', 'Blackwell sm_120a engine ready. Pick a model in White Rabbit to load.')
            return
        if not Path(self.last_model_path).is_file():
            LOGS.add('engine', 'warn', 'Last model file no longer exists: ' + self.last_model_path)
            return

        def _bg():
            try:
                LOGS.add('engine', 'info', 'Auto-loading last model on startup: ' + Path(self.last_model_path).name)
                preset = self.model_presets.get(self.last_model_path.lower()) or self.saved_params
                self.load(self.last_model_path, preset, wait=True)
            except Exception as e:
                LOGS.add('engine', 'error', 'Startup auto-load failed: ' + str(e))

        threading.Thread(target=_bg, daemon=True).start()

    def gpu_telemetry(self):
        now = time.time()
        ts, cached = self._gpu_cache
        if cached is not None and now - ts < 2.0:
            return cached
        info = None
        try:
            out = subprocess.check_output(
                [
                    'nvidia-smi',
                    '--query-gpu=name,driver_version,pstate,memory.used,memory.total,utilization.gpu,temperature.gpu,clocks.mem,power.draw,power.limit',
                    '--format=csv,noheader,nounits',
                ],
                text=True,
                timeout=3,
                creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0),
            ).strip()
            if out:
                parts = [x.strip() for x in out.splitlines()[0].split(',')]
                if len(parts) >= 10:
                    info = {
                        'name': parts[0],
                        'driver': parts[1],
                        'pstate': parts[2],
                        'vramUsedMiB': int(float(parts[3])),
                        'vramTotalMiB': int(float(parts[4])),
                        'gpuUtilPct': int(float(parts[5])),
                        'tempC': round(float(parts[6]), 1),
                        'memClockMHz': int(float(parts[7])),
                        'powerW': round(float(parts[8]), 1),
                        'powerLimitW': round(float(parts[9]), 1),
                        'nvlddmkmErrors': self._nvlddmkm_count(),
                    }
        except Exception:
            info = None
        self._gpu_cache = (now, info)
        return info

    def _nvlddmkm_count(self):
        now = time.time()
        ts, val = self._nv_err_cache
        if now - ts < 30.0:
            return val
        count = 0
        try:
            ps = (
                "$b=(Get-CimInstance Win32_OperatingSystem).LastBootUpTime;"
                "$e=Get-WinEvent -FilterHashtable @{LogName='System';ProviderName='nvlddmkm';StartTime=$b} -ErrorAction SilentlyContinue;"
                "if($e){$e.Count}else{0}"
            )
            out = subprocess.check_output(
                ['powershell', '-NoProfile', '-Command', ps],
                text=True,
                timeout=4,
                creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0),
            ).strip()
            count = int(out) if out.isdigit() else 0
        except Exception:
            count = val
        self._nv_err_cache = (now, count)
        return count

    def status(self, include_gpu=True):
        with self._lock:
            self._check_alive_locked()
            data = {
                'localBackend': self.local_backend,
                'state': self._state,
                'binPath': self.bin_path,
                'binExists': Path(self.bin_path).is_file(),
                'port': self.port,
                'url': self.base_url,
                'pid': self._proc.pid if self._proc else None,
                'loadedModel': self._loaded_model,
                'activeParams': dict(self._active_params) if self._loaded_model else None,
                'effectiveContext': self._effective_context,
                'savedParams': dict(self.saved_params),
                'modelPresets': dict(self.model_presets),
                'lastModelPath': self.last_model_path,
                'autoLoadLast': self.auto_load_last,
                'modelsDirs': list(self.models_dirs),
                'lastError': self._last_error,
                'cpuCount': os.cpu_count() or 16,
                'uptimeSec': round(time.time() - self._started_at, 1) if self._state == 'ready' and self._started_at else 0,
            }
        if include_gpu:
            data['gpu'] = self.gpu_telemetry()
        return data

    def loaded_info_dict(self):
        with self._lock:
            self._check_alive_locked()
            if self._state != 'ready' or not self._loaded_model:
                return {}
            mid = self._loaded_model['id']
            ctx = self._effective_context or self._active_params.get('context_length') or self._loaded_model.get('maxContext') or 8192
            return {
                mid: {
                    'context': int(ctx),
                    'vision': bool(self._active_params.get('use_mmproj')),
                }
            }

    def catalog_items(self):
        all_models = scan_gguf_models(self.models_dirs)
        with self._lock:
            self._check_alive_locked()
            active_path = self._loaded_model['path'].lower() if (self._state == 'ready' and self._loaded_model) else ''
            active_ctx = self._effective_context if active_path else None
            active_vision = bool(self._active_params.get('use_mmproj')) if active_path else False
        items = []
        for m in all_models:
            is_loaded = bool(active_path and m['path'].lower() == active_path)
            items.append({
                'key': m['path'],
                'id': m['id'],
                'displayName': m['displayName'],
                'loaded': is_loaded,
                'instances': [m['id']] if is_loaded else [],
                'context': active_ctx if is_loaded else m.get('maxContext'),
                'maxContext': m.get('maxContext'),
                'blockCount': m.get('blockCount'),
                'headCountKV': m.get('headCountKV'),
                'headDimK': m.get('headDimK'),
                'headDimV': m.get('headDimV'),
                'expertCount': m.get('expertCount') or 0,
                'expertUsedCount': m.get('expertUsedCount') or 0,
                'ropeFreqBase': m.get('ropeFreqBase'),
                'arch': m.get('arch') or '',
                'vision': active_vision if is_loaded else m['hasVision'],
                'reasoning': bool(re.search(r'(deepseek|r1|qwen3|thinking|reason|muse)', m['id'], re.I)),
                'reasoningDefault': '',
                'tools': True,
                'sizeGiB': m['sizeGiB'],
                'quant': m['quant'],
                'folder': m['folder'],
                'hasDraft': m['hasDraft'],
                'draftPath': m['draftPath'],
                'draftName': m['draftName'],
                'draftOptions': m['draftOptions'],
                'mmprojPath': m['mmprojPath'],
                'mmprojName': m['mmprojName'],
                'mmprojSizeGiB': m.get('mmprojSizeGiB') or 0.0,
            })
        return items

    def shutdown(self):
        self.unload(silent=True)

