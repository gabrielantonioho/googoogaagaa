import random
import time
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from itertools import combinations

from poker.action import Action
from poker.card import Card, Rank, Suit
from poker.game_state import GameState, HandRecord
from poker.internals.hand import evaluate  # The engine's own hand ranking, which every bot may import
from poker.player import Blind


# =====================================================================================================================
# v1: push/fold when short, Chen + position preflop, Monte Carlo equity against opponents' ranges after the flop.
# Every path ends in legalise(), and any error falls back to defaultAI, so the bot always returns a valid action.
# =====================================================================================================================

SHORT_STACK_BB = 12     # Below this many big blinds (effective stack), preflop play is shove or fold
TIME_BUDGET = 0.3       # Seconds of Monte Carlo per decision at most (the limit is 1s, on one CPU in the tournament)
MAX_SIMS = 600          # Enough for a steady estimate, and keeps `poker test` quick
MIN_SIMS = 40


# ---------------------------------------------------------------------------------------------------------------------
# Cards and starting-hand ranking
# ---------------------------------------------------------------------------------------------------------------------

DECK = [Card(rank, suit) for rank in Rank for suit in Suit]
VALUE = {rank: value for value, rank in enumerate(Rank, start=2)}


def chen(a: Card, b: Card) -> float:
    # Bill Chen's score for two cards
    high, low = sorted((VALUE[a.rank], VALUE[b.rank]), reverse=True)
    score = {14: 10, 13: 8, 12: 7, 11: 6}.get(high, high / 2)
    if high == low:
        return max(score * 2, 5)
    gap = high - low - 1
    score -= {0: 0, 1: 1, 2: 2, 3: 4}.get(gap, 5)
    if a.suit is b.suit:
        score += 2
    if gap <= 1 and high < 12:
        score += 1
    return score


RANKED = sorted(combinations(DECK, 2), key=lambda pair: -chen(*pair))  # All 1326 starting hands, best first
_SCORES_ASC = sorted(chen(*pair) for pair in RANKED)


def percentile(cards) -> float:
    # 0.0 = the best starting hand, 1.0 = the worst. Ties share the middle of their block.
    score = chen(*cards)
    better = len(_SCORES_ASC) - bisect_right(_SCORES_ASC, score)
    equal = bisect_right(_SCORES_ASC, score) - bisect_left(_SCORES_ASC, score)
    return (better + equal / 2) / len(_SCORES_ASC)


# ---------------------------------------------------------------------------------------------------------------------
# Opponent notes (module globals live for the whole tournament; ids stay the same even across tables)
# ---------------------------------------------------------------------------------------------------------------------

stats: defaultdict[int | None, Counter] = defaultdict(Counter)
last_hand = 0


def learn(record: HandRecord):
    global last_hand
    if record.number <= last_hand:  # Learn from each hand exactly once
        return
    last_hand = record.number

    top, street = 0, 0  # The biggest bet on this street so far
    for action in record.actions:
        if action.street != street:
            top, street = 0, action.street
        if street > 0 and top > 0:  # Facing a bet after the flop
            stats[action.id]["faced"] += 1
            stats[action.id]["folded"] += action.kind is Action.Kind.FOLD
        top = max(top, action.chips_bet)

    for player in record.players:
        preflop = [a for a in record.actions if a.id == player.id and a.street == 0]
        kinds = [a.kind for a in preflop]
        stats[player.id]["hands"] += 1
        stats[player.id]["vpip"] += Action.Kind.CALL in kinds or Action.Kind.RAISE in kinds
        stats[player.id]["pfr"] += Action.Kind.RAISE in kinds
        stats[player.id]["shove"] += any(a.kind is Action.Kind.RAISE and a.all_in for a in preflop)


def rate(id: int | None, stat: str, of: str, prior: float) -> float:
    # The share of times something happened, starting from a guess so a few hands don't decide it
    return (stats[id][stat] + prior * 5) / (stats[id][of] + 5)


def width(state: GameState, id: int | None) -> float:
    # The share of starting hands this opponent would play the way they have this hand
    mine = [a for a in state.history if a.id == id]
    preflop = [a for a in mine if a.street == 0]
    if any(a.kind is Action.Kind.RAISE and a.all_in for a in preflop):
        share = rate(id, "shove", "hands", 0.08)
    elif any(a.kind is Action.Kind.RAISE for a in preflop):
        share = rate(id, "pfr", "hands", 0.15)
    elif any(a.kind is Action.Kind.CALL for a in preflop) or not preflop:
        share = rate(id, "vpip", "hands", 0.3)
    else:
        share = 1.0  # Checked their big blind, so any two cards
    postflop_raises = sum(a.kind is Action.Kind.RAISE for a in mine if a.street > 0)
    return min(1.0, max(0.03, share * 0.6 ** postflop_raises))


# ---------------------------------------------------------------------------------------------------------------------
# Monte Carlo equity
# ---------------------------------------------------------------------------------------------------------------------

def equity(state: GameState, opponents: list, deadline: float) -> float:
    # Our chance of winning at showdown against each opponent's range, run until the time budget or MAX_SIMS
    hole, board = list(state.my_player.hole_cards), list(state.community_cards)
    if not opponents:
        return 1.0
    known = set(hole) | set(board)
    widths = [width(state, p.id) for p in opponents]
    wins, sims = 0.0, 0
    while sims < MAX_SIMS and (sims < MIN_SIMS or time.perf_counter() < deadline):
        dead, hands = set(known), []
        for share in widths:
            top = max(1, int(share * len(RANKED)))
            for _ in range(50):  # A hand from the top of their range, none of whose cards are already dealt
                pair = RANKED[random.randrange(top)]
                if pair[0] not in dead and pair[1] not in dead:
                    break
            else:
                pair = tuple(random.sample([c for c in DECK if c not in dead], 2))
            hands.append(list(pair))
            dead.update(pair)
        full = board + random.sample([c for c in DECK if c not in dead], 5 - len(board))
        ours = evaluate(hole + full)
        best = max(evaluate(hand + full) for hand in hands)
        wins += 1 if ours > best else 0.5 if ours == best else 0
        sims += 1
    return wins / sims


# ---------------------------------------------------------------------------------------------------------------------
# Reading the table
# ---------------------------------------------------------------------------------------------------------------------

class Table:
    def __init__(self, state: GameState):
        me = state.my_player
        self.state = state
        self.me = me
        self.bb = max(1, state.big_blind)
        self.max_bet = max(p.chips_bet for p in state.players)
        self.to_call = max(0, self.max_bet - me.chips_bet)
        self.left = me.chips_in_stack - self.to_call  # What we'd have behind after calling
        self.pot = state.chips_in_pot
        self.preflop = not state.community_cards
        self.opponents = [p for p in state.players if p.id != me.id and not p.has_folded]
        self.can_raise = self.left > 0 and any(p.chips_in_stack > 0 for p in self.opponents)

        biggest = max((p.chips_in_stack + p.chips_bet for p in self.opponents), default=0)
        self.effective_bb = min(me.chips_in_stack + me.chips_bet, biggest) / self.bb

        street = 0 if self.preflop else len(state.community_cards) - 2  # 3 cards -> 1, 4 -> 2, 5 -> 3
        this_street = [a for a in state.history if a.street == street]
        raises = [a for a in this_street if a.kind is Action.Kind.RAISE]
        self.raises = len(raises)
        self.raiser = raises[-1].id if raises else None
        self.facing_all_in = any(a.all_in and a.kind is Action.Kind.RAISE for a in this_street if a.id != me.id)
        first_raise = next((i for i, a in enumerate(this_street) if a.kind is Action.Kind.RAISE), len(this_street))
        self.limpers = sum(a.kind is Action.Kind.CALL for a in this_street[:first_raise])
        self.behind = self._players_behind()

    def _players_behind(self) -> int:
        # How many players still to act after us preflop: fewer is a better (later) position
        players = self.state.players
        n = len(players)
        mine = next((i for i, p in enumerate(players) if p.id == self.me.id), 0)
        small = next((i for i, p in enumerate(players) if p.blind is Blind.SMALL), None)
        if small is None:
            big = next((i for i, p in enumerate(players) if p.blind is Blind.BIG), None)
            if big is None:
                return max(1, n // 2)
            small = (big - 1) % n
        if n == 2:
            return 1 if mine == small else 0  # Heads-up the button is the small blind and acts first preflop
        button = (small - 1) % n
        order = ((mine - button) % n - 3) % n  # 0 = first to act (after the big blind)
        return n - 1 - order


# ---------------------------------------------------------------------------------------------------------------------
# Decisions
# ---------------------------------------------------------------------------------------------------------------------

def shove_width(table: Table) -> float:
    # Share of hands to open-shove with: wider in late position and the shorter we are
    base = 1.2 / (table.behind + 1)
    return min(1.0, base * (10 / max(table.effective_bb, 1)) ** 0.7)


def open_width(table: Table) -> float:
    # Share of hands to open-raise with when deeper
    return min(1.0, 0.9 / (table.behind + 1))


def call_ev(win: float, table: Table, realise: float = 1.0) -> float:
    # Chips we expect back from calling (or checking), less what it costs. Calls are capped at our stack.
    cost = min(table.to_call, table.me.chips_in_stack)
    return realise * win * (table.pot + cost) - cost


def push_fold(table: Table, deadline: float) -> Action:
    pct = percentile(table.me.hole_cards)
    all_in = Action.raise_by(max(table.left, 1))

    if table.max_bet <= table.bb:  # Nobody has raised: shove or fold (check if free)
        if pct <= shove_width(table):
            return all_in
        return Action.check() if table.to_call == 0 else Action.fold()

    # Someone raised: compare our equity against their range with the price of calling
    win = equity(table.state, table.opponents, deadline)
    if call_ev(win, table) > 0:
        # If they aren't all in, re-shoving also wins when they fold, so prefer it
        return all_in if table.can_raise and not table.facing_all_in else Action.call()
    return Action.check() if table.to_call == 0 else Action.fold()


def preflop(table: Table, deadline: float) -> Action:
    pct = percentile(table.me.hole_cards)
    bb = table.bb

    if table.max_bet <= bb:  # Unopened, or only limpers
        if pct <= open_width(table):
            target = int(2.5 * bb + table.limpers * bb)
            return Action.raise_by(max(target - table.max_bet, 1))
        if table.to_call == 0:
            return Action.check()
        if table.to_call <= bb and pct <= 1.5 * open_width(table) and table.limpers:
            return Action.call()  # Limp along cheaply with a hand just outside our opening range
        return Action.fold()

    # Facing a raise
    win = equity(table.state, table.opponents, deadline)
    stack = table.me.chips_in_stack
    if pct <= 0.03 or (win > 0.6 and len(table.opponents) == 1):
        reraise = 2 * table.max_bet  # On top of calling, so the total is 3x their bet
        if reraise >= 0.4 * stack or table.facing_all_in:
            return Action.raise_by(max(table.left, 1)) if not table.facing_all_in else Action.call()
        return Action.raise_by(reraise)
    if call_ev(win, table, 0.85) > 0 and (table.to_call <= 0.25 * stack or win > 0.5):
        return Action.call()
    return Action.check() if table.to_call == 0 else Action.fold()


def postflop(table: Table, deadline: float) -> Action:
    # From examples/exploiter.py: compare the expected chips of checking/calling against raising
    state, me = table.state, table.me
    win = equity(state, table.opponents, deadline)
    pot, to_call, left = table.pot, table.to_call, table.left
    calling = win * (pot + to_call) - to_call

    folds = 1.0  # The chance everyone folds to a raise
    for p in table.opponents:
        folds *= rate(p.id, "folded", "faced", 0.4)

    # Short of chips, every raise is all in. Called, our chances are a bit worse, as they call with their better hands.
    if left < 2 * pot or me.chips_in_stack < SHORT_STACK_BB * table.bb:
        size = left
    else:
        size = min(max(int(0.7 * (pot + to_call)), state.min_raise), left)
    raising = folds * pot + (1 - folds) * (0.85 * win * (pot + to_call + 2 * size) - to_call - size)

    if table.can_raise and size > 0 and raising > max(calling, 0):
        return Action.raise_by(size)
    if to_call == 0:
        return Action.check()
    return Action.call() if calling > 0 else Action.fold()


def decide(state: GameState, deadline: float) -> Action:
    for record in state.previous_hands:
        learn(record)

    table = Table(state)
    if table.me.chips_in_stack == 0:
        return Action.check()
    if table.preflop:
        if table.effective_bb < SHORT_STACK_BB:
            return push_fold(table, deadline)
        return preflop(table, deadline)
    return postflop(table, deadline)


def legalise(state: GameState, action: Action) -> Action:
    # Turns whatever we decided into a move the engine accepts, so we never get a "bad action"
    table = Table(state)
    kind = action.kind
    if kind is Action.Kind.FOLD:
        return Action.check() if table.to_call == 0 else action
    if kind is Action.Kind.CHECK:
        return action if table.to_call == 0 else Action.fold()
    if kind is Action.Kind.CALL:
        return Action.check() if table.to_call == 0 else action
    # A raise
    if not table.can_raise:
        return Action.check() if table.to_call == 0 else Action.call()
    amount = min(max(int(action.amount), state.min_raise), table.left)
    if amount <= 0:
        return Action.check() if table.to_call == 0 else Action.call()
    return Action.raise_by(amount)


def myAI(state: GameState) -> Action:
    deadline = time.perf_counter() + TIME_BUDGET
    try:
        return legalise(state, decide(state, deadline))
    except Exception:
        return defaultAI(state)


def defaultAI(state: GameState) -> Action: # This ai runs if myAI raises an exception, returns an invalid action or takes too long
    return Action.check() if not state.my_player.chips_in_stack or state.my_player.chips_bet == max(player.chips_bet for player in state.players) else Action.fold()
