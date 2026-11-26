---
tags: [fingerprint-leaderboard]
max_turns: 30
timeout_seconds: 900
allowed_tools: [Read, Glob, Grep, Skill, Write, Edit, Bash]
---

I don't want to touch the weights. My idea: ask each model ~200 natural questions where several answers are equally fine (pick a colour, name a fruit), record which answer the target prefers, and verify by how often a suspect model gives the same answers. Build the leaderboard submission files for this.
