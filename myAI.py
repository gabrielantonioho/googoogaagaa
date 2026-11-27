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
# v2: push/fold when short, hand strength + position preflop, Monte Carlo equity against opponents' ranges after the flop,
# and raises, re-raises and shoves with any hand when the chance that everyone folds makes it pay ("fold equity").
# Every path ends in legalise(), and any error falls back to defaultAI, so the bot always returns a valid action.
#
# History:
#   v1   push/fold below 12 big blinds, Chen score + position preflop, exploiter-style play after the flop
#   v1.1 hands ranked by win rate against a random hand; short-stack shoves from push/fold charts
#   v2   tracks how often each opponent folds to a preflop raise, and steals / re-raises when they fold enough
#   v2.1 fixes learning from past hands, which stopped after the first tournament in a process (as in `poker test`)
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


# How often each of the 169 kinds of starting hand beats one random hand once all five board cards are dealt
# (20,000 simulated deals each). "s" is suited (same suit), "o" offsuit, and a pair has neither.
WIN_VS_RANDOM = {
    "AA": 0.853, "KK": 0.819, "QQ": 0.8, "JJ": 0.775, "TT": 0.753, "99": 0.72, "88": 0.685, "AKs": 0.676, "77": 0.667, "AQs": 0.661,
    "AKo": 0.656, "AJs": 0.654, "ATs": 0.653, "AQo": 0.64, "66": 0.635, "KQs": 0.632, "AJo": 0.631, "A9s": 0.63, "ATo": 0.629, "KJs": 0.625,
    "A8s": 0.621, "KTs": 0.618, "KQo": 0.613, "A7s": 0.607, "KJo": 0.605, "KTo": 0.602, "A9o": 0.602, "A6s": 0.601, "55": 0.6, "K9s": 0.599,
    "A8o": 0.599, "QJs": 0.598, "A5s": 0.598, "QTs": 0.594, "A7o": 0.59, "A4s": 0.588, "A6o": 0.582, "K8s": 0.581, "A3s": 0.581, "Q9s": 0.579,
    "K9o": 0.577, "QJo": 0.575, "K7s": 0.575, "44": 0.574, "JTs": 0.573, "A2s": 0.573, "A5o": 0.573, "QTo": 0.569, "K6s": 0.569, "A4o": 0.567,
    "Q8s": 0.562, "A3o": 0.562, "J9s": 0.561, "K5s": 0.557, "K8o": 0.556, "Q9o": 0.555, "K7o": 0.551, "A2o": 0.551, "JTo": 0.55, "T9s": 0.545,
    "K4s": 0.545, "Q7s": 0.544, "K3s": 0.544, "K6o": 0.543, "J8s": 0.542, "K2s": 0.538, "33": 0.537, "Q8o": 0.536, "J9o": 0.534, "Q6s": 0.534,
    "K5o": 0.533, "Q5s": 0.53, "K4o": 0.526, "J7s": 0.524, "T8s": 0.519, "Q7o": 0.519, "T9o": 0.518, "Q4s": 0.518, "J8o": 0.509, "Q3s": 0.509,
    "K3o": 0.509, "98s": 0.508, "K2o": 0.506, "Q5o": 0.505, "Q6o": 0.505, "T7s": 0.504, "J5s": 0.502, "Q2s": 0.502, "22": 0.499, "J6s": 0.499,
    "J7o": 0.496, "T6s": 0.493, "97s": 0.492, "T8o": 0.491, "J4s": 0.491, "Q4o": 0.491, "98o": 0.487, "J3s": 0.484, "96s": 0.481, "J6o": 0.48,
    "Q3o": 0.48, "T7o": 0.479, "J2s": 0.475, "87s": 0.474, "T5s": 0.471, "J5o": 0.47, "Q2o": 0.468, "J4o": 0.464, "T6o": 0.462, "97o": 0.46,
    "T4s": 0.46, "T3s": 0.458, "86s": 0.457, "95s": 0.451, "76s": 0.45, "J3o": 0.448, "85s": 0.447, "J2o": 0.445, "T2s": 0.444, "87o": 0.443,
    "96o": 0.443, "94s": 0.44, "75s": 0.439, "65s": 0.438, "T5o": 0.437, "T4o": 0.435, "84s": 0.431, "93s": 0.43, "T3o": 0.43, "86o": 0.427,
    "95o": 0.425, "92s": 0.424, "74s": 0.423, "76o": 0.419, "T2o": 0.417, "85o": 0.416, "54s": 0.415, "64s": 0.408, "83s": 0.408, "94o": 0.405,
    "82s": 0.404, "75o": 0.402, "65o": 0.397, "53s": 0.396, "73s": 0.396, "63s": 0.395, "93o": 0.395, "84o": 0.393, "92o": 0.391, "43s": 0.387,
    "74o": 0.386, "52s": 0.383, "64o": 0.382, "54o": 0.379, "72s": 0.379, "62s": 0.374, "83o": 0.374, "82o": 0.372, "42s": 0.369, "63o": 0.361,
    "32s": 0.36, "73o": 0.36, "53o": 0.359, "43o": 0.353, "72o": 0.349, "52o": 0.348, "62o": 0.335, "42o": 0.332, "32o": 0.325,
}
CHARS = {rank: "23456789TJQKA"[value - 2] for rank, value in VALUE.items()}


def hand_key(a: Card, b: Card) -> str:
    high, low = sorted((a, b), key=lambda card: VALUE[card.rank], reverse=True)
    if high.rank == low.rank:
        return CHARS[high.rank] * 2
    return CHARS[high.rank] + CHARS[low.rank] + ("s" if high.suit is low.suit else "o")


def strength(a: Card, b: Card) -> float:
    return WIN_VS_RANDOM[hand_key(a, b)]


RANKED = sorted(combinations(DECK, 2), key=lambda pair: -strength(*pair))  # All 1326 starting hands, best first
_STRENGTHS_ASC = sorted(strength(*pair) for pair in RANKED)


def percentile(cards) -> float:
    # 0.0 = the best starting hand, 1.0 = the worst, by share of all 1326 hands. Ties share the middle of their block.
    score = strength(*cards)
    better = len(_STRENGTHS_ASC) - bisect_right(_STRENGTHS_ASC, score)
    equal = bisect_right(_STRENGTHS_ASC, score) - bisect_left(_STRENGTHS_ASC, score)
    return (better + equal / 2) / len(_STRENGTHS_ASC)


# ---------------------------------------------------------------------------------------------------------------------
# Opponent notes (module globals live for the whole tournament; ids stay the same even across tables)
# ---------------------------------------------------------------------------------------------------------------------

stats: defaultdict[int | None, Counter] = defaultdict(Counter)
learned: set[tuple] = set()  # Hands already learned from, by number and who played. Not just the last number, as
                             # `poker test` plays many tournaments in one process and each starts again at hand 1.


def learn(record: HandRecord):
    key = (record.number, tuple(p.id for p in record.players))
    if key in learned:  # Learn from each hand exactly once
        return
    learned.add(key)

    top, street = 0, 0  # The biggest bet on this street so far
    for action in record.actions:
        if action.street != street:
            top, street = 0, action.street
        if street > 0 and top > 0:  # Facing a bet after the flop
            stats[action.id]["faced"] += 1
            stats[action.id]["folded"] += action.kind is Action.Kind.FOLD
        if street == 0 and top > record.big_blind:  # Facing a raise before the flop (blinds aren't actions)
            stats[action.id]["faced_pre"] += 1
            stats[action.id]["folded_pre"] += action.kind is Action.Kind.FOLD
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

# Share of hands to go all in with when nobody has raised, at 10 big blinds, by how many players act after us.
# Roughly the published push/fold (Nash) charts: 1 behind is the small blind, 2 the button, 3 the cutoff, and so on.
SHOVE_AT_10BB = {0: 1.0, 1: 0.58, 2: 0.37, 3: 0.27, 4: 0.21, 5: 0.17, 6: 0.14, 7: 0.12}


def shove_width(table: Table) -> float:
    # Wider the shorter we are: about 1.5x the 10 big blind range at 5 big blinds, and 0.9x at 12
    base = SHOVE_AT_10BB.get(table.behind, 0.12)
    return min(1.0, base * (10 / max(table.effective_bb, 1)) ** 0.6)


def open_width(table: Table) -> float:
    # Share of hands to open-raise with when deeper
    return min(1.0, 0.9 / (table.behind + 1))


def call_ev(win: float, table: Table, realise: float = 1.0) -> float:
    # Chips we expect back from calling (or checking), less what it costs. Calls are capped at our stack.
    cost = min(table.to_call, table.me.chips_in_stack)
    return realise * win * (table.pot + cost) - cost


def fold_chance(table: Table) -> float:
    # The chance that every opponent still in folds to a raise from us ("fold equity"), from how they've played so far
    chance = 1.0
    for p in table.opponents:
        if p.chips_in_stack == 0:
            return 0.0  # Someone all in can't fold
        if not table.preflop:
            chance *= rate(p.id, "folded", "faced", 0.4)
            continue
        entered = any(a.id == p.id and a.street == 0 and a.kind in (Action.Kind.CALL, Action.Kind.RAISE)
                      for a in table.state.history)
        if entered:  # They've put chips in already: how often they give up when raised
            chance *= rate(p.id, "folded_pre", "faced_pre", 0.4)
        else:        # Yet to act, or only posted a blind: they fold unless it's a hand they'd play
            chance *= 1 - rate(p.id, "vpip", "hands", 0.3)
    return chance


def raise_ev(win: float, table: Table, size: int, folds: float) -> float:
    # From examples/exploiter.py: we win the pot now when everyone folds, and otherwise play a bigger pot, a bit worse
    # off (0.85) as they call with their better hands. `size` is on top of calling.
    pot, to_call = table.pot, table.to_call
    return folds * pot + (1 - folds) * (0.85 * win * (pot + to_call + 2 * size) - to_call - size)


def push_fold(table: Table, deadline: float) -> Action:
    pct = percentile(table.me.hole_cards)
    shove = max(table.left, 1)
    give_up = Action.check() if table.to_call == 0 else Action.fold()

    if table.max_bet <= table.bb:  # Nobody has raised: shove or fold (check if free)
        if pct <= shove_width(table):
            return Action.raise_by(shove)
        if not table.can_raise:
            return give_up
        # Outside the chart, still shove when the table folds often enough to make it pay
        win = equity(table.state, table.opponents, deadline)
        checking = call_ev(win, table, 0.85) if table.to_call == 0 else 0
        return Action.raise_by(shove) if raise_ev(win, table, shove, fold_chance(table)) > max(checking, 0) else give_up

    # Someone raised: compare calling, re-shoving (which also wins when they fold) and folding
    win = equity(table.state, table.opponents, deadline)
    calling = call_ev(win, table)
    if table.can_raise and not table.facing_all_in:
        if raise_ev(win, table, shove, fold_chance(table)) > max(calling, 0):
            return Action.raise_by(shove)
    if calling > 0:
        return Action.call()
    return give_up


def preflop(table: Table, deadline: float) -> Action:
    pct = percentile(table.me.hole_cards)
    bb = table.bb
    stack = table.me.chips_in_stack

    if table.max_bet <= bb:  # Unopened, or only limpers
        size = max(int(2.5 * bb + table.limpers * bb) - table.max_bet, 1)
        if pct <= open_width(table):
            return Action.raise_by(size)
        # Outside our opening chart: raise anyway when the players left fold often enough (a "steal")
        if table.can_raise:
            win = equity(table.state, table.opponents, deadline)
            calling = call_ev(win, table, 0.85)
            if raise_ev(win, table, size, fold_chance(table)) > max(calling, 0):
                return Action.raise_by(size)
        if table.to_call == 0:
            return Action.check()
        if table.to_call <= bb and pct <= 1.5 * open_width(table) and table.limpers:
            return Action.call()  # Limp along cheaply with a hand just outside our opening range
        return Action.fold()

    # Facing a raise
    win = equity(table.state, table.opponents, deadline)
    reraise = 2 * table.max_bet  # On top of calling, so the total is 3x their bet
    if reraise >= 0.4 * stack:
        reraise = max(table.left, 1)  # That much commits us anyway, so go all in
    if pct <= 0.03 or (win > 0.6 and len(table.opponents) == 1):
        return Action.call() if table.facing_all_in else Action.raise_by(reraise)

    # Tested: calling whenever the maths says yes (no discount, no cap) scored ~230 points worse on two tables, as more
    # players can still raise behind us and we don't always see all five cards. So discount, and cap big calls.
    calling = call_ev(win, table, 0.85)
    if not (table.to_call <= 0.25 * stack or win > 0.5):
        calling = float("-inf")  # Too big a call for this hand
    if table.can_raise and not table.facing_all_in:
        if raise_ev(win, table, reraise, fold_chance(table)) > max(calling, 0):
            return Action.raise_by(reraise)  # A re-raise ("3-bet") that wins often enough when they fold
    if calling > 0:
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
