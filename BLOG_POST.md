# The Better Model Lost: What RankFlow Taught Me About Recommendation Systems

I built RankFlow AI expecting model complexity to win. It did not.

The project recommends news in two stages. A neural two-tower searches 51,282 articles, then a ranker turns 200 candidates into a ten-story feed. The interesting result was not the architecture—it was where the architecture failed.

The first retriever achieved only 0.0303 Recall@200. Manual review confirmed that every one of 15 inspected failures was a candidate miss. Once the correct story is absent, no ranker can recover it. I mined hard negatives and continued contrastive training. Recall@200 rose to 0.0378, and downstream NDCG@10 rose by 23.2%.

Then LightGBM beat the neural ranker on validation log loss, but lost to logistic regression on NDCG@10. A paired test across 2,000 users put the logistic-minus-GBDT difference at 0.00281 with p=0.0046. Ten seeded replays found an average GBDT lift of -30.0% ± 3.53%. The production decision was simple: keep the control.

Finally, I added category diversity. A weight of 0.20 increased category coverage by 48.5% while reducing NDCG by 2.8%. That trade is not automatically good or bad. It needs an explicit product constraint.

The main lesson is that recommendation engineering is not a contest for the fanciest model. Candidate quality, metric alignment, uncertainty, and product objectives decide whether a system is actually better.
