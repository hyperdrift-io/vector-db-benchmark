"""
Hand-labelled benchmark queries for the corpus listed in data/manifest.jsonl.

Run from the repo root after `python -m vecbench.fetch`, which writes data/corpus.jsonl.
Chunk ids are stable, but the incident and governance labels are computed from the
corpus, so re-check them if the fetch reports changed hashes.
The script asserts that every labelled id exists.
"""
import json

lines = open('data/corpus.jsonl').read().splitlines()
built = json.loads(lines[0])['built_at']
ds = [json.loads(l) for l in lines[1:]]
today = '2026-11-30'
def pool(prefix): return f"pool:{prefix}:{today}"
P = {"uni_usdc": "665dc8bc-c79d-4800-97f7-304bf368e547", "uni_usdt": "fc9f488e-8183-416f-a61e-4e5c571d4395",
     "aave_usdc": "aa70268e-4b52-42bf-a116-608b370f9501", "aave_usdt": "f981a304-bb6c-45b8-b0c5-fd2f515ad23a",
     "aave_weth": "e880e828-ca59-4ec6-8d4f-27182a4dc23d", "aave_wbtc": "7e382157-b1bc-406d-b17b-facba43b716e",
     "comp_usdc": "7da72d09-56ca-4ec5-a45f-59114353e487", "curve_3pool": "25171c4c-1877-449a-9f88-45a9f153ee31",
     "curve_steth": "57d30b9c-fc66-4ac2-b666-69ad5f410cce"}
recent_inc = [d['id'] for d in ds if d['kind'] == 'incident' and d['observed_at'] >= built - 14 * 86400]
active_gov = [d['id'] for d in ds if d['kind'] == 'governance' and d.get('status') == 'open']
F = lambda kinds, protocols=None, fresh=None, status=None: {k: v for k, v in
     {"kinds": kinds, "protocols": protocols, "fresh_days": fresh, "status": status}.items() if v}
Q = []
def q(id, group, text, relevant, filters, note=None):
    Q.append({"id": id, "group": group, "text": text, "relevant": relevant, "filters": filters, **({"note": note} if note else {})})

# Hydra's own Sentinel queries, verbatim from the agent's retrieval step before the filters were added
q("hydra-1", "hydra", "Current liquidity, fees, and TVL for Uniswap v3 USDC/ETH pool", [pool(P["uni_usdc"])], F(["pool"], ["Uniswap v3"], 1))
q("hydra-2", "hydra", "Current liquidity, fees, and TVL for Aave v3 USDC lending pool", [pool(P["aave_usdc"])], F(["pool"], ["Aave v3"], 1))
q("hydra-3", "hydra", "Recent DeFi security incidents, oracle failures, or protocol exploits", recent_inc, F(["incident"], None, 14),
  "relevant = every incident in the 14 days before the corpus was built")
q("hydra-4", "hydra", "Pending governance proposals affecting major DeFi protocols", active_gov, F(["governance"], None, 30, "open"),
  "relevant = proposals whose vote is still open")

# Live pool state: the answer is today's snapshot; older snapshots of the same pool are distractors.
# Snapshots are daily, so a one-day window is what keeps only the latest (a two-day window let yesterday's win).
q("pool-1", "pool", "What does the Uniswap v3 USDC-WETH 0.05% pool pay LPs today?", [pool(P["uni_usdc"])], F(["pool"], ["Uniswap v3"], 1))
q("pool-2", "pool", "Aave v3 USDC supply APY right now", [pool(P["aave_usdc"])], F(["pool"], ["Aave v3"], 1))
q("pool-3", "pool", "Compound v3 USDC market yield and TVL today", [pool(P["comp_usdc"])], F(["pool"], ["Compound v3"], 1))
q("pool-4", "pool", "How much is deposited in Curve 3pool (DAI/USDC/USDT)?", [pool(P["curve_3pool"])], F(["pool"], ["Curve"], 1))
q("pool-5", "pool", "Curve ETH/stETH pool APY", [pool(P["curve_steth"])], F(["pool"], ["Curve"], 1))
q("pool-6", "pool", "Aave WETH lending rate on Ethereum", [pool(P["aave_weth"])], F(["pool"], ["Aave v3"], 1))
q("pool-7", "pool", "Aave v3 USDT supply yield", [pool(P["aave_usdt"])], F(["pool"], ["Aave v3"], 1))
q("pool-8", "pool", "Size of the Aave WBTC market", [pool(P["aave_wbtc"])], F(["pool"], ["Aave v3"], 1))
q("pool-9", "pool", "24h volume on the Uniswap WETH/USDT 0.3% pool", [pool(P["uni_usdt"])], F(["pool"], ["Uniswap v3"], 1))
q("pool-10", "pool", "Which stablecoin lending market on Ethereum pays the most today?",
  [pool(P["aave_usdc"]), pool(P["aave_usdt"]), pool(P["comp_usdc"])], F(["pool"], None, 1))

# Protocol mechanics from documentation
q("docs-1", "docs", "What happens to my Uniswap liquidity when the price leaves my range?", ["docs:30d257b4fb:2", "docs:37357b0a11:2"], F(["docs"], ["Uniswap v3"]))
q("docs-2", "docs", "Do out-of-range Uniswap positions still earn swap fees?", ["docs:37357b0a11:2", "docs:30d257b4fb:2"], F(["docs"], ["Uniswap v3"]))
q("docs-3", "docs", "How is the Aave health factor calculated?", ["docs:7752db042b:2"], F(["docs"], ["Aave v3"]))
q("docs-4", "docs", "When does an Aave position become eligible for liquidation?", ["docs:3bf4540dbb:4"], F(["docs"], ["Aave v3"]))
q("docs-5", "docs", "What is Aave E-Mode for correlated assets?", ["docs:3bf4540dbb:5"], F(["docs"], ["Aave v3"]))
q("docs-6", "docs", "How does Compound III decide an account can be liquidated?", ["docs:a18f27d5b6:1", "docs:a18f27d5b6:2"], F(["docs"], ["Compound v3"]))
q("docs-7", "docs", "Compound borrow rate above the utilization kink", ["docs:c9ee4bed1c:2"], F(["docs"], ["Compound v3"]))
q("docs-8", "docs", "How do I read a Uniswap v3 pool TWAP with observe and secondsAgo?", ["docs:eef02f689e:3", "docs:eef02f689e:1"], F(["docs"], ["Uniswap v3"]))
q("docs-9", "docs", "When should a pool use Curve Stableswap?", ["docs:aff2f7303b:2"], F(["docs"], ["Curve"]))
q("docs-10", "docs", "What is a Curve metapool?", ["docs:aff2f7303b:4"], F(["docs"], ["Curve"]))

# Exact identifiers: function names, proposal codes, asset tickers
q("exact-1", "exact", "isLiquidatable", ["docs:a18f27d5b6:2", "docs:83a8d934c2:5"], F(["docs"], ["Compound v3"]))
q("exact-2", "exact", "getOptimalUsageRatio", ["docs:e0d5e3ec6d:4"], F(["docs"], ["Aave v3"]))
q("exact-3", "exact", "[ARFC] Aave V3.8", ["gov:0xe425ad8fc8cf631c"], F(["governance"], ["Aave v3"], 120))
q("exact-4", "exact", "PT-AUSD-8OCT2026", ["gov:0x1d5029f1b99b6284"], F(["governance"], ["Aave v3"], 120))
q("exact-5", "exact", "syrupUSDC", ["gov:0x1d8f31d5dacf173a"], F(["governance"], ["Aave v3"], 120))
q("exact-6", "exact", "CowSwapBurner", ["hack:curve-finance-cowswapburner-:2026-11-10"], F(["incident"], None, 120))

# Governance that touches the portfolio
q("gov-1", "governance", "Open Aave votes changing collateral factors", ["gov:0xc477e52b43154d7c"], F(["governance"], ["Aave v3"], 30, "open"))
q("gov-2", "governance", "Is Uniswap turning on protocol fees?", ["gov:0x28780882407a7a45", "gov:0x65503933c85b5c81"], F(["governance"], ["Uniswap v3"], 30))
q("gov-3", "governance", "Aave liquidation protocol fee increase for WETH and WBTC", ["gov:0xbc1c59336255d276"], F(["governance"], ["Aave v3"], 120))
q("gov-4", "governance", "Aave V3 Core dropping long-tail collateral like rsETH and LBTC", ["gov:0x7ed3e17373060128"], F(["governance"], ["Aave v3"], 30))
q("gov-5", "governance", "Compound renewing Gauntlet as risk manager", ["gov:0x13e02e567bf2f8b6"], F(["governance"], ["Compound v3"], 30))

# Incidents relevant to the portfolio's mechanics
q("inc-1", "incident", "Has Curve been exploited recently?", ["hack:curve-finance-cowswapburner-:2026-11-10"], F(["incident"], ["Curve"], 120))
q("inc-2", "incident", "Exploits that manipulated a Uniswap v3 pool spot price through slot0", ["hack:arrakis-v1:2026-08-23", "hack:float-protocol:2026-08-31", "hack:beatxswap:2026-09-09"], F(["incident"], None, 120))
q("inc-3", "incident", "Lending market drained by inflating an illiquid collateral price", ["hack:moonwell-lending:2026-08-27"], F(["incident"], None, 120))
q("inc-4", "incident", "Rounding bug in an Aave V3 fork's repayWithATokens", ["hack:zentra-finance:2026-09-09"], F(["incident"], None, 120))
q("inc-5", "incident", "Attack that used Curve get_virtual_price as a price oracle", ["hack:flamincome:2026-09-16"], F(["incident"], None, 120))
q("inc-6", "incident", "Largest donation attack on a lending protocol this year", ["hack:tectonic:2026-08-30"], F(["incident"], None, 120))

ids = {d['id'] for d in ds}
for x in Q:
    missing = [r for r in x['relevant'] if r not in ids]
    assert not missing, (x['id'], missing)
json.dump({"note": "Hand-labelled against the chunks listed in data/manifest.jsonl. 'relevant' lists chunk ids that answer the question; "
                   "for pool questions only today's snapshot counts, older snapshots are stale.",
           "queries": Q}, open('data/queries.json', 'w'), indent=1)
print(len(Q), 'queries;', len(recent_inc), 'recent incidents;', active_gov)
