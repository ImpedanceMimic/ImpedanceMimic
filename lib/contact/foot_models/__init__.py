"""
Foot-model registry.

A foot model is a module of this package that defines VERSION, RADIUS,
SOLREF, SOLIMP, FRICTION, CONDIM, sphere_specs(side), all_sphere_specs() and
contact_geom_names(side=None). Its id is '<module>-v<VERSION>'. This id is the
directory name under xml_train/ and contact_fit/ and the `fm_id` key of every
config in rl/configs/.

  from lib.contact import foot_models
  fm = foot_models.get('falisse8-v1')       # -> module lib.contact.foot_models.falisse8
  foot_models.fm_id(fm)                     # -> 'falisse8-v1'
  foot_models.resolve(x)                    # module or id string -> module

Every consumer of sphere names (model_utils.load_canonical, ...) resolves the
module from the fm_id here.
"""
from __future__ import annotations
import importlib
import re
from types import ModuleType

KNOWN = ('falisse8-v1',)
_ID_RE = re.compile(r'^([a-z][a-z0-9_]*)-v(\d+)$')


def parse(fm_id: str) -> tuple[str, int]:
    """'falisse8-v1' -> ('falisse8', 1)."""
    m = _ID_RE.match(fm_id or '')
    if not m:
        raise ValueError(f"bad foot-model id {fm_id!r}: expected '<name>-v<N>', "
                         f"e.g. {KNOWN[0]!r}")
    return m.group(1), int(m.group(2))


def get(fm_id: str) -> ModuleType:
    """Resolve an fm_id to its module; the module VERSION must match the id."""
    name, version = parse(fm_id)
    modname = f'{__name__}.{name}'
    try:
        mod = importlib.import_module(modname)
    except ModuleNotFoundError as e:
        if e.name != modname:
            raise
        raise ValueError(f'unknown foot model {name!r} (from {fm_id!r}); known: {KNOWN}') from e
    if int(mod.VERSION) != version:
        raise ValueError(f'{fm_id!r}: module {name} is VERSION {mod.VERSION}, not {version}')
    return mod


def fm_id(module: ModuleType) -> str:
    """Module -> its id ('falisse8-v1')."""
    return f'{module.__name__.rsplit(".", 1)[-1]}-v{module.VERSION}'


def resolve(fm) -> ModuleType:
    """Accept a foot-model module or an fm_id string; return the module."""
    return get(fm) if isinstance(fm, str) else fm
