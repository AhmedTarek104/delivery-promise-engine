# Delivery Promise Engine

**What delivery date should a marketplace promise, and which orders should it step in to rescue?**

Scored on 52,612 real orders from January to August 2018 (Olist, Brazil). Every method below is compared at Olist's own late rate, 7.75%.

| Method | Average promise |
|---|---|
| **This model** | **21.3 days** |
| Olist's own dates | 23.4 days |
| Percentiles of recent deliveries per route | 23.7 days |
| Olist's dates, adjusted by one factor each week | 26.7 days |

**The model promises 2.2 days less per order at the same reliability** (95% interval: 1.4 to 3.1 days).

**Is that just a correction of Olist's dates?** No. The last row multiplies Olist's own promise by a weekly factor learned only from past deliveries. I tried it with four learning windows, and also by adding days instead of multiplying. All eight versions did worse than Olist's own dates, at 24.2 to 29.1 days. One number for every order can't fix dates that are too long for some orders and too short for others, and it reacts late when delivery times change.

## Three findings

**1. "Just promise faster" is wrong.** More than half of orders arrive within 10 days, while customers are told about 23. That looks like two wasted weeks, but delivery times vary so much that keeping 92% of promises needs long ones. Cutting the average promise to 17 days would make about 1 in 6 orders late.

**2. The damage starts around day 4.** Orders 1 to 3 days late average 3.3 stars, against 4.1 when they arrive on the day. At 4 to 7 days late the average is 2.0. Rescue effort should focus on orders heading for long delays.

**3. The rescue list doesn't need machine learning.** Following up on the riskiest 10% of shipments catches 30% of late orders, 3 times better than random. A simple rule (days left minus the route's recent transit time) does exactly as well as a LightGBM model. I would use the rule.

## What I would do with it

1. Launch the new promise as an A/B test. This dataset has no browsing data, so it **can't show whether shorter promises increase sales**. That is the main thing to learn.
2. Use the rule to flag shipments at risk, and tell those customers before the date passes.
3. Watch late rates by state. At the 90% setting (8.4% late overall), lateness in Maranhão falls from 20% to 11%, with promises 4 days longer. In São Paulo it rises from 5% to 8%, with promises 4 days shorter. Someone has to decide whether that trade is fair.

## How it works

- **Promise:** a LightGBM model estimates a slow case delivery time from distance, product size, seller speed, route speed and current backlog. A multiplier, refreshed weekly from recent deliveries, turns it into a date for the chosen reliability.
- **Warning:** at shipping, orders are ranked by their chance of missing the promised date.
- **No peeking at the future:** models are refitted monthly, and every feature uses only events dated before the order. A test changes future deliveries and checks that no earlier feature moves.
- **Development and test:** design choices used September to December 2017 only. The 2018 months were not a clean first look. An earlier version, which did worse than Olist (27 days at a 7% late rate), was also run over 2018, so I had seen its overall result before fixing the design on 2017 data.

## Limits

- The comparison reads the model's curve at Olist's late rate after the fact. In live use, reliability drifts: the 97% setting picked in development gave 3.3% late in the test months, not the 8% seen in development.
- Results vary by month. In February 2018, 14% of orders missed Olist's date and 16% missed the model's.
- Late orders are compared with orders on time, not randomised, so the star ratings show association rather than proof.
- One marketplace, one country, 2017 to 2018.

## Run it

```bash
pip install -r requirements.txt
# see data/README.md for the database
python -m promise_engine.backtest --period development
python -m promise_engine.backtest --period test
python -m promise_engine.scaled_baseline
python -m promise_engine.report
python -m unittest discover -s tests
```

Results are saved in [`outputs/`](outputs/).
