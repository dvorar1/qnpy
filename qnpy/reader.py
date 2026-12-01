"""Reading AnalysisTree (AT) files with uproot -- no ROOT / AnalysisTree library needed.

An AT tree has one branch per detector, e.g.

    SimEventHeader.        AnalysisTree::EventHeader               (one entry per event)
    SimParticles.          AnalysisTree::Detector<Particle>        (list of particles per event)
    FsdHits.               AnalysisTree::Detector<Hit>             (list of hits per event)
    FsdHits2SimParticles.  AnalysisTree::Matching                  (hit index -> particle index)

Every channel has built-in members (px_, py_, pz_, mass_, pid_ / x_, y_, z_, signal_ ...)
and user fields stored in float_fields_/int_fields_/bool_fields_. The positions of the
user fields are written in the "Configuration" object of the file.

The reader returns the data chunk by chunk as a `Chunk`, which knows how to get a
field of any branch (`chunk.get("SimParticles", "pT")`) and how to follow a matching
from one branch to another (`chunk.link("FsdHits", "SimParticles")`).
"""
from __future__ import annotations

import glob
import os
import re
from dataclasses import dataclass, field

import awkward as ak
import numpy as np
import uproot

# ---------------------------------------------------------------------------
# branch kinds and their derived ("default") fields
# ---------------------------------------------------------------------------

KINDS = {  # substring of the C++ class name -> kind
    "EventHeader": "event",
    "Matching": "matching",
    "Particle": "particle",
    "Track": "track",
    "Hit": "hit",
    "Module": "module",
}


def kind_from_typename(typename: str) -> str | None:
    for key, kind in KINDS.items():
        if key in typename:
            return kind
    return None


def _p(d):
    return np.sqrt(d["px"] ** 2 + d["py"] ** 2 + d["pz"] ** 2)


# derived field name -> (needed members, function of the member dict)
DERIVED = {
    "particle": {
        "pT": (("px", "py"), lambda d: np.hypot(d["px"], d["py"])),
        "phi": (("px", "py"), lambda d: np.arctan2(d["py"], d["px"])),
        "p": (("px", "py", "pz"), _p),
        "eta": (("px", "py", "pz"), lambda d: np.arctanh(d["pz"] / _p(d))),
        "rapidity": (("px", "py", "pz", "mass"),
                     lambda d: 0.5 * np.log((np.sqrt(_p(d) ** 2 + d["mass"] ** 2) + d["pz"])
                                            / (np.sqrt(_p(d) ** 2 + d["mass"] ** 2) - d["pz"]))),
        "energy": (("px", "py", "pz", "mass"), lambda d: np.sqrt(_p(d) ** 2 + d["mass"] ** 2)),
    },
    "hit": {
        "phi": (("x", "y"), lambda d: np.arctan2(d["y"], d["x"])),
        "r": (("x", "y"), lambda d: np.hypot(d["x"], d["y"])),
    },
    "module": {},
    "event": {},
}
DERIVED["track"] = {k: v for k, v in DERIVED["particle"].items() if "mass" not in v[0]}

# names of members as they appear in the tree -> field name
# (AT versions differ: float_fields_ / floats_, TVector3 vtx_pos_ / float vtx_pos_[3])
MEMBER_RENAME = {"fX": "vtx_x", "fY": "vtx_y", "fZ": "vtx_z",
                 "float_fields_": "__floats", "floats_": "__floats", "int_fields_": "__ints", "ints_": "__ints",
                 "bool_fields_": "__bools", "bools_": "__bools", "vtx_pos_[3]": "__vtx"}
SKIP_MEMBERS = {"fUniqueID", "fBits", "channels_", "vtx_pos_", "branch1_id_", "branch2_id_"}
CUSTOM_VECTORS = {"float": "__floats", "int": "__ints", "bool": "__bools"}
VTX = ("vtx_x", "vtx_y", "vtx_z")  # from __vtx (float[3])


# ---------------------------------------------------------------------------
# one chunk of events
# ---------------------------------------------------------------------------

@dataclass
class BranchData:
    """Fields of one branch for one chunk of events.

    For channel branches (particles, hits, ...) each field is a jagged array
    [event][channel]; for event headers a flat array [event].
    """
    name: str
    kind: str
    fields: dict = field(default_factory=dict)  # field name -> array (members + custom fields)

    @property
    def is_event(self) -> bool:
        return self.kind == "event"

    def available(self) -> set:
        return set(self.fields) | set(DERIVED.get(self.kind, {}))

    def get(self, name: str):
        if name in self.fields:
            return self.fields[name]
        derived = DERIVED.get(self.kind, {})
        if name in derived:
            needs, fn = derived[name]
            value = fn({n: self.get(n) for n in needs})
            self.fields[name] = value
            return value
        raise KeyError(f"branch '{self.name}' has no field '{name}'. Available: {sorted(self.available())}")


class Chunk:
    """A block of events: all requested branches + matchings."""

    def __init__(self, n_events: int, branches: dict, matchings: dict | None = None):
        self.n_events = n_events
        self.branches: dict[str, BranchData] = branches
        # matching name ("A2B") -> (keys, values) jagged arrays, and the inverted map
        self.matchings = matchings or {}
        self._links = {}

    def kind(self, branch: str) -> str:
        return self.branches[branch].kind

    def get(self, branch: str, name: str):
        if branch not in self.branches:
            raise KeyError(f"branch '{branch}' not loaded. Loaded: {sorted(self.branches)}")
        return self.branches[branch].get(name)

    def n_channels(self, branch: str):
        b = self.branches[branch]
        any_field = next(iter(b.fields.values()))
        return ak.num(any_field, axis=1)

    # -- matching ------------------------------------------------------------
    def link(self, base: str, other: str):
        """For every channel of `base`, the index of the matched channel in `other` (-1 = no match).

        Uses the matching branch "base2other" (direct map) or "other2base" (inverted map).
        """
        key = (base, other)
        if key in self._links:
            return self._links[key]
        if f"{base}2{other}" in self.matchings:
            keys, vals = self.matchings[f"{base}2{other}"]["direct"]
        elif f"{other}2{base}" in self.matchings:
            keys, vals = self.matchings[f"{other}2{base}"]["inverted"]
        else:
            raise KeyError(f"no matching between '{base}' and '{other}' "
                           f"(looked for '{base}2{other}' and '{other}2{base}'; have {sorted(self.matchings)})")
        idx = _dense_index(keys, vals, self.n_channels(base))
        self._links[key] = idx
        return idx

    def select_events(self, mask) -> "Chunk":
        mask = np.asarray(mask, dtype=bool)
        branches = {n: BranchData(b.name, b.kind, {k: v[mask] for k, v in b.fields.items()})
                    for n, b in self.branches.items()}
        matchings = {n: {d: (k[mask], v[mask]) for d, (k, v) in m.items()} for n, m in self.matchings.items()}
        return Chunk(int(mask.sum()), branches, matchings)


def _dense_index(keys, vals, n_channels):
    """Turn a per-event map {channel -> matched index} into a jagged array of length n_channels (-1 = none)."""
    n_channels = np.asarray(n_channels, dtype=np.int64)
    offsets = np.concatenate([[0], np.cumsum(n_channels)])
    flat = np.full(offsets[-1], -1, dtype=np.int64)
    kc = np.asarray(ak.num(keys, axis=1))
    k = np.asarray(ak.flatten(keys), dtype=np.int64)
    v = np.asarray(ak.flatten(vals), dtype=np.int64)
    ev = np.repeat(np.arange(len(kc)), kc)
    ok = (k >= 0) & (k < n_channels[ev])
    flat[offsets[ev[ok]] + k[ok]] = v[ok]
    return ak.unflatten(flat, n_channels)


# ---------------------------------------------------------------------------
# AnalysisTree file reader
# ---------------------------------------------------------------------------

def expand_files(files) -> list[str]:
    """Accept a path, glob, *.list file (one path per line) or a list of those."""
    if isinstance(files, (str, os.PathLike)):
        files = [str(files)]
    out = []
    for f in files:
        f = os.path.expanduser(os.path.expandvars(str(f)))
        if f.endswith(".list") or f.endswith(".txt"):
            with open(f) as fh:
                out += expand_files([line.strip() for line in fh if line.strip() and not line.startswith("#")])
        elif any(c in f for c in "*?["):
            out += sorted(glob.glob(f))
        else:
            out.append(f)
    if not out:
        raise FileNotFoundError(f"no input files matched {files}")
    return out


@dataclass
class BranchInfo:
    name: str          # without the trailing dot, e.g. "SimParticles"
    tree_name: str     # as in the tree, e.g. "SimParticles."
    kind: str
    leaves: dict       # member name -> full leaf name in the tree
    custom: dict = field(default_factory=dict)  # field name -> (type, index)

    def available(self):
        out = {m for m in self.leaves if not m.startswith("__")} | set(self.custom) | set(DERIVED.get(self.kind, {}))
        return out | (set(VTX) if "__vtx" in self.leaves else set())


class ATReader:
    def __init__(self, files, tree: str = "rTree", field_ids: dict | None = None):
        self.files = expand_files(files)
        self.tree_name = tree
        with uproot.open(self.files[0]) as f:
            if tree not in f:
                trees = [k for k, c in f.classnames().items() if c == "TTree"]
                raise KeyError(f"tree '{tree}' not in {self.files[0]}; trees there: {trees}")
            self.branches = self._scan(f[tree])
            self._read_configuration(f)
        for full, spec in (field_ids or {}).items():  # manual override "Branch/field": [type, index]
            b, name = full.split("/")
            self.branches[b].custom[name] = (spec[0], int(spec[1]))

    # -- structure -----------------------------------------------------------
    @staticmethod
    def _scan(tree) -> dict[str, BranchInfo]:
        infos = {}
        for top in tree.branches:
            kind = kind_from_typename(top.typename or "") or kind_from_typename(getattr(top, "streamer", None) and
                                                                               top.streamer.typename or "")
            if kind is None:
                continue
            name = top.name.rstrip(".")
            leaves = {}
            for sub in top.itervalues(recursive=True):
                if sub.branches:  # only leaves
                    continue
                if kind not in ("event", "matching") and ".channels_." not in sub.name:
                    continue  # detector-level members (id_ of the detector...) are not per channel
                member = sub.name.split(".")[-1]
                member = MEMBER_RENAME.get(member, member)
                if member in SKIP_MEMBERS:
                    continue
                if kind == "matching":
                    leaves[sub.name] = sub.name
                else:
                    leaves[member if member.startswith("__") else member.rstrip("_")] = sub.name
            if not leaves and kind == "matching":  # map not split: read the whole object
                leaves[top.name] = top.name
            infos[name] = BranchInfo(name, top.name, kind, leaves)
        return infos

    def _read_configuration(self, f):
        """Read user field positions (float_fields_[i] ...) from the AT Configuration object."""
        try:
            cfg = f["Configuration"]
            for bc in cfg.member("branches_"):
                name = str(bc.member("name_"))
                if name not in self.branches:
                    continue
                for base in _walk_bases(bc):
                    if not base.has_member("map_"):
                        continue
                    cls = base.classname
                    ftype = "float" if "float" in cls else "int" if "<int" in cls else "bool" if "bool" in cls else None
                    if ftype is None:
                        continue
                    for key, val in _map_items(base.member("map_")):
                        idx = int(val.member("id_")) if hasattr(val, "member") else int(val)
                        if idx >= 0:
                            self.branches[name].custom[str(key)] = (ftype, idx)
        except Exception as err:  # noqa: BLE001 -- uproot cannot read some AT versions -> own parser
            try:
                for name, fields in parse_configuration_raw(f).items():
                    if name in self.branches:
                        self.branches[name].custom.update(fields)
                self.config_error = None
            except Exception as err2:  # noqa: BLE001 -- custom fields may still be given by hand
                self.config_error = f"{err!r}; raw parser: {err2!r}"
        else:
            self.config_error = None

    @property
    def kinds(self) -> dict[str, str]:
        return {n: b.kind for n, b in self.branches.items()}

    def fields_of(self) -> dict[str, set]:
        return {n: b.available() for n, b in self.branches.items()}

    def describe(self) -> str:
        lines = [f"files: {len(self.files)} (first: {self.files[0]})", f"tree: {self.tree_name}"]
        if self.config_error:
            lines.append(f"!! could not read Configuration: {self.config_error!r}")
        for b in self.branches.values():
            lines.append(f"\n[{b.name}]  kind={b.kind}")
            lines.append("  members : " + ", ".join(sorted(m for m in b.available() - set(b.custom)
                                                         - set(DERIVED.get(b.kind, {})))))
            if b.custom:
                lines.append("  custom  : " + ", ".join(f"{k}({t}[{i}])" for k, (t, i) in sorted(b.custom.items())))
            if DERIVED.get(b.kind):
                lines.append("  derived : " + ", ".join(DERIVED[b.kind]))
        return "\n".join(lines)

    # -- reading -------------------------------------------------------------
    def _leaves_for(self, need: dict[str, set]) -> dict[str, str]:
        """need: branch -> set of field names. Returns leaf name -> (branch, what)."""
        wanted = {}
        for bname, fields in need.items():
            if bname not in self.branches:
                raise KeyError(f"branch '{bname}' not in the file. Branches: {sorted(self.branches)}")
            info = self.branches[bname]
            if info.kind == "matching":
                for leaf in info.leaves.values():
                    wanted[leaf] = (bname, None)
                continue
            members = set()
            for fname in fields:
                if fname in info.leaves:
                    members.add(fname)
                elif fname in VTX and "__vtx" in info.leaves:
                    members.add("__vtx")
                elif fname in info.custom:
                    members.add(CUSTOM_VECTORS[info.custom[fname][0]])
                elif fname in DERIVED.get(info.kind, {}):
                    members |= set(DERIVED[info.kind][fname][0])
                else:
                    raise KeyError(f"branch '{bname}' has no field '{fname}'. Available: {sorted(info.available())}")
            members.add(next(m for m in info.leaves if not m.startswith("__")))  # one leaf for the channel count
            for m in members:
                if m not in info.leaves:
                    raise KeyError(f"branch '{bname}' has no member '{m}' in the tree")
                wanted[info.leaves[m]] = (bname, m)
        return wanted

    def iterate(self, need: dict[str, set], step_size="200 MB", max_events=None):
        """Yield Chunk objects. `need` maps branch name -> set of field names to read."""
        wanted = self._leaves_for(need)
        n_done = 0
        for path in self.files:
            with uproot.open(path) as f:
                tree = f[self.tree_name]
                stop = None if max_events is None else max(0, min(tree.num_entries, max_events - n_done))
                if stop == 0:
                    return
                for arrays in tree.iterate(filter_branch=lambda b: b.name in wanted, step_size=step_size,
                                           entry_stop=stop, library="ak", how=dict):
                    chunk = self._make_chunk(arrays, wanted, need)
                    n_done += chunk.n_events
                    yield chunk
            if max_events is not None and n_done >= max_events:
                return

    def _make_chunk(self, arrays: dict, wanted: dict, need: dict) -> Chunk:
        raw = {}  # branch -> member -> array
        for leaf, arr in arrays.items():
            bname, member = wanted[leaf]
            raw.setdefault(bname, {})[member if member else leaf] = arr
        n_events = len(next(iter(arrays.values())))
        branches, matchings = {}, {}
        for bname, members in raw.items():
            info = self.branches[bname]
            if info.kind == "matching":
                matchings[bname] = _read_matching(members)
                continue
            fields = {m: a for m, a in members.items() if not m.startswith("__")}
            if "__vtx" in members:
                for i, v in enumerate(VTX):
                    fields[v] = members["__vtx"][:, i]
            for fname in need[bname]:
                if fname in info.custom and fname not in fields:
                    ftype, idx = info.custom[fname]
                    vec = members[CUSTOM_VECTORS[ftype]]
                    fields[fname] = vec[..., idx]
            branches[bname] = BranchData(bname, info.kind, fields)
        return Chunk(n_events, branches, matchings)


def parse_configuration_raw(f) -> dict:
    """Read field names/ids from the AnalysisTree "Configuration" object byte by byte.

    Layout (ROOT streaming, every object starts with 4 bytes byte count + 2 bytes version):
      Configuration: TObject, name_ (string), branches_ map<ulong, BranchConfig> (memberwise), ...
      BranchConfig:  VectorConfig<int>, VectorConfig<float>, VectorConfig<bool>, name_, title_, id_, type_
      VectorConfig:  map_ map<string, ConfigElement{short id_; string title_}> (memberwise), size_
    Returns {branch name: {field: (type, index)}} for fields with index >= 0.
    """
    import struct
    key = f.key("Configuration")
    chunk, cursor = key.get_uncompressed_chunk_cursor()
    b = bytes(cursor.bytes(chunk, key.data_uncompressed_bytes, {}))

    def header(p):  # -> (end, version, p after header)
        bc = struct.unpack(">I", b[p:p + 4])[0] & ~0x40000000
        return p + 4 + bc, struct.unpack(">H", b[p + 4:p + 6])[0], p + 6

    def raw_string(p):
        n = b[p]
        p += 1
        if n == 255:
            n = struct.unpack(">I", b[p:p + 4])[0]
            p += 4
        return b[p:p + n].decode(), p + n

    def obj_string(p):  # std::string member streamed with its own header
        _, _, p = header(p)
        return raw_string(p)

    def collection_head(p):  # memberwise map header -> (end, count, p)
        end, _, p = header(p)
        p += 6  # value-class version + checksum
        return end, struct.unpack(">I", b[p:p + 4])[0], p + 4

    def vector_config(p):
        end, _, p = header(p)
        mend, n, p = collection_head(p)
        out = {}
        if n:
            _, _, p = header(p)  # keys block
            keys = []
            for _ in range(n):
                k, p = raw_string(p)
                keys.append(k)
            for k in keys:
                eend, _, q = header(p)
                out[k] = struct.unpack(">h", b[q:q + 2])[0]
                p = eend
        return out, end

    p = 6 + 10  # Configuration header + TObject (version, fUniqueID, fBits)
    _, p = obj_string(p)
    _, n_branches, p = collection_head(p)
    p += 8 * n_branches  # map keys (ulong)
    result = {}
    for _ in range(n_branches):
        bend, _, p = header(p)
        fields = {}
        for ftype in ("int", "float", "bool"):
            ids, p = vector_config(p)
            fields.update({k: (ftype, i) for k, i in ids.items() if i >= 0})
        name, p = obj_string(p)
        result[name] = fields
        p = bend
    return result


def _walk_bases(model):
    yield model
    for b in getattr(model, "bases", []) or []:
        yield from _walk_bases(b)


def _map_items(m):
    if hasattr(m, "keys") and hasattr(m, "values"):
        keys, vals = m.keys(), m.values()
        return list(zip(list(keys), list(vals)))
    return list(m.items())


def _read_matching(members: dict) -> dict:
    """Find direct and inverted maps in a Matching branch, whatever way uproot delivered them."""
    out = {}
    for direction, prefix in (("direct", "match_"), ("inverted", "match_inverted_")):
        keys = vals = None
        for leaf, arr in members.items():
            last = leaf.split("/")[-1].split(".")
            # split map:  ...match_.first / ...match_.second
            if len(last) >= 2 and last[-2] == prefix.rstrip("_") + "_" and last[-1] in ("first", "second"):
                if last[-1] == "first":
                    keys = arr
                else:
                    vals = arr
            elif last[-1] in (prefix, prefix.rstrip("_")):
                keys, vals = _unzip_map(arr)
            elif prefix in ak.fields(arr):  # whole Matching object
                keys, vals = _unzip_map(arr[prefix])
        if keys is not None and vals is not None:
            out[direction] = (ak.values_astype(keys, np.int64), ak.values_astype(vals, np.int64))
    if not out:
        raise RuntimeError(f"cannot understand matching branch, leaves: {list(members)}")
    if "inverted" not in out:  # build it from the direct one
        k, v = out["direct"]
        out["inverted"] = (v, k)
    return out


def _unzip_map(arr):
    arr = ak.Array(arr)
    fields = ak.fields(arr)
    for a, b in (("first", "second"), ("keys", "values"), ("0", "1")):
        if a in fields and b in fields:
            return arr[a], arr[b]
    if len(fields) == 2:
        return arr[fields[0]], arr[fields[1]]
    raise RuntimeError(f"unknown map layout with fields {fields}")


QUALIFIED = re.compile(r"\b([A-Za-z_]\w*)/([A-Za-z_]\w*)\b")
