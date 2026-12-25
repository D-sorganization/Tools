---
issue: 6548
summary: "plot_engine exponential trendlines now fail closed on zero or negative y instead of masking them into a perfect R2, and the shared exponential helper folds the origin back only when that keeps the published scale readable."
title: "Reject Non-Positive Ordinates and Keep Century-Scale Exponential Scales Centred"
---
