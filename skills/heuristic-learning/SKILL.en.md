# Heuristic Learning

English translation of the [installable skill](SKILL.md) · [Project](../../README.md)

Keep two records. For each input, note what the program observed and why it chose an action. After each round, note which results changed your mind and what you want to test next.

- Replay similar successes and failures side by side. Where did the program lose the signal that distinguishes them? Separate observations from explanations.
- For each proposal, find a case where it would choose differently from the current program. After two rounds of parameter tuning, pick an assumption all candidates share and try to disprove it.
- To choose between rules, find inputs where they disagree. To challenge the whole approach, find an input where the current rules agree and an alternative explanation predicts the opposite. Before changing the input, ask whether the correct answer should change too.
- Run the smallest experiment that could change your choice. Write down what you would do under each outcome. Save individual predictions and compare which cases each edit fixes, breaks or still misses.
- After a new best result, delete or combine old rules and replay the failures they once fixed. Record one experiment worth trying first when a similar pattern recurs.

## What to try next

| Observation | First experiment |
|---|---|
| Five proposals almost always agree. | Trace a case on which two proposals should disagree. Find where their execution paths converge. |
| Two rounds have only reordered candidates. | Count how often the correct answer was absent. Keep the ranking and budget fixed and change how candidates are generated. |
| Adding a signal hurts, and removing it also hurts. | Try it separately in generation, filtering and scoring. Check where it helps and which other evidence it displaces. |
| Two edits work alone but become unstable together. | Run the original, each single edit and both edits on the same inputs at the same numerical precision. Trace the cases each one fixes. |
| A small experiment and deployment rank the methods differently. | Start with the most likely cause. Change one condition at a time until the ranking flips. |
| Upstream accuracy improves, but the next stage struggles. | Feed each upstream result to the same downstream program. Measure local accuracy, downstream error and the final outcome. When both programs can change, revise them and their interface together, then compare with each single change. |
| Nobody remembers why a complex module is still needed. | Hold the rest of the pipeline fixed and delegate one decision to a simple rule. Replay the cases where the two disagree. Keep what works, then try the next decision. |
