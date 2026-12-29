"""Match registrations with the unregistrations that undo them.

A registration and an unregistration pair when they are in the same group (for
example ``minifilter``) and share an identity:

* ``("const", address)``: the callback routine (Ps* notify routines) or the
  callback record (KeRegisterBugCheck*) passed as a constant address;
* ``("load", address)``: a handle, cookie or callout id that the registration
  stores into the global at ``address`` and the unregistration loads from it, or a
  routine / record that both calls load from the global at ``address``;
* ``("guid", text)``: a WFP callout key (FwpsCalloutUnregisterByKey0).

Identities of different kinds are never compared: a routine loaded from a global may
or may not be a given constant.  Process notify routines pair only within one API
variant (see :data:`VARIANT_GROUPS`).

Status per registration:

* ``paired``: a matching unregistration exists;
* ``unpaired``: the binary has no unregistration that can match it (none in its
  group, or every one in its group is resolved, comparable and names something else),
  and no call site was lost (see ``missing`` of :func:`pair`);
* ``undetermined``: the registration's identity is unresolved, or the group has
  an unregistration (or a Remove flag) that is not resolved, or that names its
  target in a way that cannot be compared, and could match; or no unregistration
  can match it but call sites were lost, so one may have been missed.
"""

from __future__ import annotations

import heapq
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple, TypeVar

from .api_table import spec_for
from .bounds import Bounded
from .errors import attempt, failure_reason
from .model import Registration, Unregistration

__all__ = ["MAX_PAIRED_LISTED", "VARIANT_GROUPS", "pair", "scope"]

#: Sites named in one status reason before "and N more".
LISTED = 8
#: Most matching unregistrations kept in :attr:`Registration.paired_with` (``paired_count`` has the total), so the
#: pairing result stays linear in the number of sites however many of them share one identity.
MAX_PAIRED_LISTED = 64
#: Cancellation is polled every this many registrations.
_POLL_EVERY = 64

Identity = Tuple[str, Any]
_Item = TypeVar("_Item")
#: Up to this many entries over several identity lists, the distinct total is counted exactly; beyond, it is the
#: largest list (a lower bound, worded "at least"), so no answer costs more than its own lists once.
_EXACT_UNION = 4 * MAX_PAIRED_LISTED


def _first_and_total(lists: List[List[_Item]], limit: int, key: Callable[[_Item], int]) -> Tuple[List[_Item], int, bool]:
    """``(first ``limit`` distinct items in ``key`` order, distinct total, whether the total is exact)``.

    The single union of the per-identity index lists (each sorted by ``key``): it merges
    them lazily and stops after ``limit`` distinct items, so a registration that shares
    an identity with thousands of sites costs O(``limit`` x lists), never a full union.
    """
    lists = [items for items in lists if items]
    if len(lists) <= 1:
        only = lists[0] if lists else []
        return list(only[:limit]), len(only), True
    first: List[_Item] = []
    seen_key: Optional[int] = None
    for item in heapq.merge(*lists, key=key):
        if key(item) != seen_key:
            seen_key = key(item)
            first.append(item)
            if len(first) >= limit:
                break
    if sum(len(items) for items in lists) <= _EXACT_UNION:
        return first, len({key(item) for items in lists for item in items}), True
    return first, max(len(items) for items in lists), False


def _listing(items: List[str], total: int, exact: bool = True) -> str:
    """``items`` and how many more; the single wording of every list in a status reason.

    ``exact`` False: ``total`` is a lower bound (see :func:`_first_and_total`), said as such.
    """
    text = ", ".join(items)
    text = f"{text} and {total - len(items)} more" if total > len(items) else text
    return text if exact else f"{text} (at least that many)"


#: Groups whose registration API also removes, and only removes what that same API registered.
#: The kernel does not remove a PsSetCreateProcessNotifyRoutineEx routine through
#: PsSetCreateProcessNotifyRoutine (it returns STATUS_PROCEDURE_NOT_FOUND), so each variant
#: is its own pairing scope.
VARIANT_GROUPS = ("process",)


_VARIANT_NOTE = "the routine is also removed through"


def scope(group: str, api: str) -> str:
    """The pairing scope of a site: its group, split by API variant for :data:`VARIANT_GROUPS`."""
    return f"{group}:{api}" if group in VARIANT_GROUPS else group


class _Index:
    """Unregistrations and unresolved Remove-flag registrations indexed by scope and identity.

    Built once, and every per-registration answer (:meth:`matches`, :meth:`possible_flag_sites`,
    :meth:`other_variants`, :meth:`foreign`) is memoized per (scope, identities) and keeps
    at most :data:`MAX_PAIRED_LISTED` sites, so pairing is linear in the number of sites
    even when thousands of registrations and unregistrations share one identity.
    """

    def __init__(self, registrations: Sequence[Registration], unregistrations: Sequence[Unregistration]) -> None:
        self.unregistrations = unregistrations
        self.in_group: Dict[str, int] = {}
        self.open: Dict[str, List[int]] = {}
        self.by_identity: Dict[Tuple[str, Identity], List[int]] = {}
        #: Resolved unregistrations by scope and identity kind (``const``, ``load``, ``guid``).
        self.by_kind: Dict[str, Dict[str, List[int]]] = {}
        #: Unregistrations of a variant group by (group, identity), whatever their variant.
        self.any_variant: Dict[Tuple[str, Identity], List[int]] = {}
        #: :meth:`foreign` answers, computed once per (scope, identity kinds).
        self._foreign: Dict[Tuple[str, Tuple[str, ...]], List[int]] = {}
        #: :meth:`of_kinds` answers, computed once per (scope, identity kinds).
        self._of_kinds: Dict[Tuple[str, Tuple[str, ...]], List[int]] = {}
        #: :meth:`matches` answers ``(first matches, total, exact)``, computed once per (scope, identities).
        self._matches: Dict[Tuple[str, Tuple[Identity, ...]], Tuple[List[int], int, bool]] = {}
        #: :meth:`possible_flag_sites` answers ``(first sites, count, exact)``, computed once per (scope, identities).
        self._flags: Dict[Tuple[str, Tuple[Identity, ...]], Tuple[List[Registration], int, bool]] = {}
        #: The variant APIs that remove one identity, computed once per (group, identity).
        self._variants: Dict[Tuple[str, Identity], Tuple[str, ...]] = {}
        #: The (scope, identity, certain) lists whose unregistrations were marked by :meth:`mark` (each once).
        self._marked: Dict[Tuple[str, Identity, bool], None] = {}
        #: How many answers were computed (not taken from the memo), for the linearity tests.
        self.computed = 0
        #: How call sites were lost before pairing (``None``: none was), see :func:`pair`.
        self.missing: Optional[str] = None
        for index, unregistration in enumerate(unregistrations):
            group = scope(unregistration.group, unregistration.site.api)
            self.in_group[group] = self.in_group.get(group, 0) + 1
            if unregistration.identity is None or unregistration.uncertain:
                # An identity that may differ at run time decides nothing: it may undo any registration of its group.
                self.open.setdefault(group, []).append(index)
            else:
                self.by_identity.setdefault((group, unregistration.identity), []).append(index)
                self.by_kind.setdefault(group, {}).setdefault(unregistration.identity[0], []).append(index)
                if unregistration.group in VARIANT_GROUPS:
                    self.any_variant.setdefault((unregistration.group, unregistration.identity), []).append(index)
        #: Unresolved Remove-flag registrations: all of them, those without an identity, and by identity.
        self.flag_all: Dict[str, List[Tuple[int, Registration]]] = {}
        self.flag_anonymous: Dict[str, List[Tuple[int, Registration]]] = {}
        self.flag_by_identity: Dict[Tuple[str, Identity], List[Tuple[int, Registration]]] = {}
        for position, registration in enumerate(registrations):
            if registration.remove_flag_resolved:
                continue
            group = scope(registration.group, registration.site.api)
            entry = (position, registration)
            self.flag_all.setdefault(group, []).append(entry)
            if not registration.identities:
                self.flag_anonymous.setdefault(group, []).append(entry)
            for identity in dict.fromkeys(registration.identities):
                self.flag_by_identity.setdefault((group, identity), []).append(entry)

    def foreign(self, group: str, kinds: Iterable[str]) -> List[int]:
        """The resolved unregistrations of ``group`` whose identity kind is none of ``kinds`` (memoized)."""
        key = (group, tuple(sorted(set(kinds))))
        found = self._foreign.get(key)
        if found is None:
            found = sorted(i for kind, items in self.by_kind.get(group, {}).items() if kind not in key[1]
                           for i in items)
            self._foreign[key] = found
        return found

    def of_kinds(self, group: str, kinds: Iterable[str]) -> List[int]:
        """The resolved unregistrations of ``group`` whose identity kind is one of ``kinds`` (memoized)."""
        key = (group, tuple(sorted(set(kinds))))
        found = self._of_kinds.get(key)
        if found is None:
            self.computed += 1
            found = sorted(i for kind in key[1] for i in self.by_kind.get(group, {}).get(kind, ()))
            self._of_kinds[key] = found
        return found

    def matches(self, group: str, identities: Iterable[Identity]) -> Tuple[List[int], int, bool]:
        """``(the first MAX_PAIRED_LISTED matching unregistrations, their total, whether it is exact)``, memoized.

        It marks nothing: whether a match is certain is known only after the verdict
        (:meth:`mark`, called by :func:`_pair_one`).
        """
        key = (group, tuple(identities))
        found = self._matches.get(key)
        if found is None:
            self.computed += 1
            lists = [self.by_identity.get((group, identity), []) for identity in key[1]]
            found = _first_and_total(lists, MAX_PAIRED_LISTED, int)
            self._matches[key] = found
        return found

    def mark(self, group: str, identities: Iterable[Identity], certain: bool) -> None:
        """Mark the unregistrations of ``group`` that name one of ``identities``; the single place a match is set.

        ``certain``: the registration is ``paired`` through these identities (none is an
        alternative or doubtful), so the unregistrations are ``matched``; otherwise they
        only may undo it (``possible_match``).  Each (scope, identity, certainty) list is
        marked once, so the marking is linear in the number of unregistrations whatever
        the number of registrations that share an identity.
        """
        for identity in identities:
            key = (group, identity, certain)
            if key in self._marked:
                continue
            self._marked[key] = None
            for item in self.by_identity.get((group, identity), ()):
                if certain:
                    self.unregistrations[item].matched = True
                else:
                    self.unregistrations[item].possible_match = True

    def possible_flag_sites(self, group: str, identities: List[Identity]) -> Tuple[List[Registration], int, bool]:
        """The first :data:`LISTED` unresolved Remove-flag sites that could undo a registration, their count and
        whether the count is exact (else a lower bound)."""
        key = (group, tuple(identities))
        found = self._flags.get(key)
        if found is None:
            self.computed += 1
            found = self._flag_sites(group, identities)
            self._flags[key] = found
        return found

    def _flag_sites(self, group: str, identities: List[Identity]) -> Tuple[List[Registration], int, bool]:
        if not identities:
            every = self.flag_all.get(group, [])
            return [r for _, r in every[:LISTED]], len(every), True
        anonymous = self.flag_anonymous.get(group, [])
        lists = [self.flag_by_identity.get((group, identity), []) for identity in identities]
        named, total, exact = _first_and_total(lists, LISTED, _position)
        first = sorted(anonymous[:LISTED] + named, key=_position)[:LISTED]
        return [r for _, r in first], len(anonymous) + total, exact

    def other_variants(self, group: str, api: str, identities: List[Identity]) -> Tuple[str, ...]:
        """The other variant APIs that remove one of ``identities`` in ``group`` (memoized per identity)."""
        apis = set()
        for identity in identities:
            found = self._variants.get((group, identity))
            if found is None:
                self.computed += 1
                found = tuple(sorted({self.unregistrations[item].site.api
                                      for item in self.any_variant.get((group, identity), ())}))
                self._variants[(group, identity)] = found
            apis.update(found)
        return tuple(sorted(apis - {api}))


def _position(entry: Tuple[int, Registration]) -> int:
    return entry[0]


def pair(registrations: Sequence[Registration], unregistrations: Sequence[Unregistration],
         cancelled: Optional[Callable[[], bool]] = None, problems: Optional[List[str]] = None,
         missing: Optional[str] = None) -> bool:
    """Set ``status``, ``status_reason`` and ``paired_with`` on each registration (in place).

    ``Unregistration.matched`` is set on every unregistration that certainly undoes a
    ``paired`` registration, ``Unregistration.possible_match`` on one that only may (see
    :func:`_mark_matches`; :func:`.model.match_state` renders both).
    Ps*-process registrations whose Remove flag is not a constant act as possible
    unregistrations of the same routine.  Returns ``False`` when ``cancelled()``
    stopped the pairing; the registrations not reached are then ``undetermined``.  Each
    registration is paired through the single guard (:func:`.errors.attempt`): one that
    fails is ``undetermined`` with the reason, and the failure is appended to ``problems``;
    the others are still paired.

    ``missing`` names how call sites were lost before pairing (a failed read, a cap, a
    skipped site); then no unregistration found is not proof that none exists, so a
    registration that would be ``unpaired`` is ``undetermined`` with that reason.  The
    single place the verdict ``unpaired`` is given is :func:`_unpaired`.
    """
    index = _Index(registrations, unregistrations)
    index.missing = missing
    loop = Bounded(registrations, cancelled=cancelled, poll_every=_POLL_EVERY)
    for registration in loop:
        _done, failure = attempt(lambda: _pair_one(registration, index))
        if failure is not None:
            registration.status = "undetermined"
            registration.paired_with = []
            registration.paired_count = 0
            registration.status_reason = f"pairing this registration failed ({failure_reason(failure)})"
            if problems is not None:
                problems.append(f"{registration.site.api} at {registration.site.address:#x}: "
                                f"{registration.status_reason}; it is undetermined")
    if loop.was_cancelled:
        for rest in registrations[loop.count:]:
            rest.status = "undetermined"
            rest.paired_with = []
            rest.paired_count = 0
            rest.status_reason = "the analysis was cancelled before this registration was paired"
        return False
    return True


def _site(unregistration: Unregistration) -> str:
    return f"{unregistration.site.api} at {unregistration.site.address:#x}"


def _open_site(unregistration: Unregistration) -> str:
    """An unresolved unregistration as listed in a reason; one whose identity is uncertain says so."""
    if unregistration.uncertain and unregistration.identity is not None:
        return f"{_site(unregistration)} ({_identity_text(unregistration.identity)}, which may differ at run time)"
    return _site(unregistration)


def _pair_one(registration: Registration, index: _Index) -> None:
    unregistrations = index.unregistrations
    group = scope(registration.group, registration.site.api)
    identities = list(dict.fromkeys(registration.identities))
    doubtful = [identity for identity in identities if identity in registration.uncertain_identities]
    matched, total, exact = index.matches(group, identities)
    if registration.group in VARIANT_GROUPS:
        _note_other_variants(registration, identities, index)
    if matched and doubtful and not index.matches(group, [i for i in identities if i not in doubtful])[1]:
        # Only an identity that may differ at run time matches: it never confirms a pairing (as on the other side).
        registration.paired_with = []
        registration.paired_count = 0
        registration.status = "undetermined"
        index.mark(group, doubtful, certain=False)
        sites = _listing([_site(unregistrations[i]) for i in matched[:LISTED]], total, exact)
        registration.status_reason = (f"{sites} undo{'es' if total == 1 else ''} it only if it is registered with "
                                      f"{', '.join(_identity_text(i) for i in doubtful)}, which was read while the "
                                      "run-time stores into it could not all be read and may differ at run time")
        return
    if matched:
        registration.paired_with = list(matched)
        registration.paired_count = total
        sites = _listing([_site(unregistrations[i]) for i in matched[:LISTED]], total, exact)
        missing = _unmatched_alternatives(registration, group, identities, index)
        _mark_matches(registration, group, identities, doubtful, index, paired=not missing)
        if missing:
            registration.status = "undetermined"
            registration.status_reason = (f"{sites} undo{'es' if total == 1 else ''} it only if it is registered "
                                          "with the identity they name; it may be registered with "
                                          f"{', '.join(_identity_text(i) for i in missing)} instead (set at run "
                                          "time or in the image), which no unregistration names")
            return
        registration.status = "paired"
        registration.status_reason = f"undone by {sites}"
        return
    registration.paired_with = []
    registration.paired_count = 0
    if not registration.remove_flag_resolved:
        registration.status = "undetermined"
        registration.status_reason = ("the Remove flag is not a constant, so this call may itself be the "
                                      "unregistration")
        return
    open_unregistrations = index.open.get(group, [])
    flag_sites, flag_count, flag_exact = index.possible_flag_sites(group, identities)
    if not index.in_group.get(group) and not flag_count:
        _unpaired(registration, index, f"no {', '.join(_counterparts(registration))} call was found in this "
                                       f"binary{_variant_suffix(registration)}")
        return
    if open_unregistrations or flag_count:
        registration.status = "undetermined"
        where = [_open_site(unregistrations[i]) for i in open_unregistrations[:LISTED]]
        where += [f"{r.site.api} at {r.site.address:#x} (Remove flag not constant)" for r in flag_sites]
        where = where[:LISTED]
        registration.status_reason = ("an unresolved unregistration may undo it: "
                                      f"{_listing(where, len(open_unregistrations) + flag_count, flag_exact)}")
        return
    if not identities:
        registration.status = "undetermined"
        registration.status_reason = ("its handle, routine or record is not resolved, so it cannot be matched "
                                      "with the unregistrations found")
        return
    doubted = _doubted_kinds(doubtful, group, index)
    if doubted:
        registration.status = "undetermined"
        where = [_site(unregistrations[i]) for i in doubted[:LISTED]]
        registration.status_reason = (f"it is registered with {', '.join(_identity_text(i) for i in doubtful)}, "
                                      "read while the run-time stores into it could not all be read; code may set "
                                      "another one at run time, which an unregistration of its group may name: "
                                      f"{_listing(where, len(doubted))}")
        return
    foreign = index.foreign(group, (kind for kind, _ in identities))
    if foreign:
        registration.status = "undetermined"
        where = [f"{_site(unregistrations[i])} ({_kind_text(unregistrations[i].identity)})" for i in foreign[:LISTED]]
        registration.status_reason = ("an unregistration names its target in a way that cannot be compared with "
                                      f"this registration ({_kind_text(identities[0])}): "
                                      f"{_listing(where, len(foreign))}")
        return
    _unpaired(registration, index, "every unregistration found in its group undoes something else"
                                   f"{_variant_suffix(registration)}")


def _unpaired(registration: Registration, index: _Index, reason: str) -> None:
    """The single place a registration is found ``unpaired``: a fact only when no call site was lost.

    When call sites were lost (``index.missing``), the unregistration that undoes it may be
    among them, so it is ``undetermined`` and the reason names the loss.
    """
    if index.missing:
        registration.status = "undetermined"
        registration.status_reason = (f"{reason}, but {index.missing}, so an unregistration that undoes it may have "
                                      "been missed")
        return
    registration.status = "unpaired"
    registration.status_reason = reason


def _mark_matches(registration: Registration, group: str, identities: List[Identity], doubtful: List[Identity],
                  index: _Index, paired: bool) -> None:
    """Mark the unregistrations that match ``registration``: certain only through a certain identity of a pair.

    An identity that is an alternative (a callout key set at run time, or the one in the
    image) or doubtful (read while run-time stores were lost) is only possibly the one the
    registration uses, so the unregistrations that name it only possibly undo it; so does
    every match of a registration that is not ``paired``.
    """
    alternatives = set(registration.identity_alternatives)
    certain = [identity for identity in identities if identity not in alternatives and identity not in doubtful]
    if paired and certain and index.matches(group, certain)[1]:
        index.mark(group, certain, certain=True)
        index.mark(group, [identity for identity in identities if identity not in certain], certain=False)
        return
    index.mark(group, identities, certain=False)


def _doubted_kinds(doubtful: List[Identity], group: str, index: _Index) -> List[int]:
    """The resolved unregistrations of ``group`` that name the kind of an identity that may differ at run time."""
    if not doubtful:
        return []
    return index.of_kinds(group, (kind for kind, _ in doubtful))


def _unmatched_alternatives(registration: Registration, group: str, identities: List[Identity],
                            index: _Index) -> List[Identity]:
    """The alternative identities no unregistration names, when no other identity of the registration matched.

    A registration with :attr:`Registration.identity_alternatives` is registered with
    exactly one of them (not known which): a match through an identity that is not an
    alternative (a handle slot) is certain; a match through only some alternatives is not.
    """
    alternatives = list(dict.fromkeys(registration.identity_alternatives))
    if not alternatives:
        return []
    certain = [identity for identity in identities if identity not in alternatives]
    if certain and index.matches(group, certain)[1]:
        return []
    return [identity for identity in alternatives if not index.matches(group, [identity])[1]]


def _identity_text(identity: Identity) -> str:
    kind, value = identity
    if kind == "guid":
        return f"the callout key {value}"
    return f"{value:#x}" if isinstance(value, int) else str(value)


def _variant_suffix(registration: Registration) -> str:
    if any(note.startswith(_VARIANT_NOTE) for note in registration.notes):
        return " (a removal through another variant does not remove it)"
    return ""


def _kind_text(identity: Optional[Identity]) -> str:
    kind = identity[0] if identity else ""
    return {"const": "a constant address", "load": "a value loaded from a global",
            "guid": "a callout key"}.get(kind, "unresolved")


def _note_other_variants(registration: Registration, identities: List[Identity], index: _Index) -> None:
    """Note removals of the same routine through another variant: the kernel does not honour them."""
    found = index.other_variants(registration.group, registration.site.api, identities)
    if found:
        registration.notes.append(f"{_VARIANT_NOTE} {', '.join(sorted(found))}, a different "
                                  f"variant than the registration ({registration.site.api}); the kernel only "
                                  "removes a routine through the variant that registered it, so that call does "
                                  "not undo this registration")


def _counterparts(registration: Registration) -> List[str]:
    spec = spec_for(registration.site.api)
    names = list(spec.unregister_with) if spec is not None else []
    return names or ["unregistration"]
