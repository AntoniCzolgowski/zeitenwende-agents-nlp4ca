# Analysis of the replay (machine-made, 2 Dec 2026)

Everything here is computed from the saved files in results/ by the scripts in src/. No number was checked by a human yet.

- summary.json: all headline numbers (src/analyze.py). Length, the 100 billion fund and "Zeitenwende" counts, following the room, emotion against reason, party distance, AQuA, the discourse quality classifiers, ideas, votes, free floor, Min-K%.
- speeches_scored.tsv, party_distance.tsv, room.tsv, er_real_vs_A.tsv, aqua_per_speech.tsv, dqi_per_speech.tsv, votes_long.tsv: the tables behind it.
- ideas_long.tsv: every concrete proposal the first coder (Qwen3.6) found, with its theme, party, speaker and German quote. idea_themes.tsv, idea_party_*.tsv: shares by theme and party (src/idea_themes.py, idea_party.py). The first coder misses positions a speaker states in passing, so on the real speeches these tables undercount rejections.
- stance_speeches.tsv, stance_agreement.tsv, stance_report.txt: the second pass of the coder on 17 positions with their direction (src/code_stance.py, stance_analysis.py), and its agreement with an independent recode of 66 speeches (results_recheck/). It is reliable for most positions (kappa 0.6 to 0.9) and weak for "end sanctions" (0.37), refugees (0.50) and the NATO eastern flank (0.47): it sometimes reads an attack on a measure as support for it.
- compass_recode.tsv and charts/compass_afd.png: positions on two axes built from the debate (for or against rearming, confront or ease off Russia), from the independent recode only (src/compass.py).
- charts/: drafts in the look of the slides.

Known limits: one debate, one agent model (Gemma 4 31B), four real AfD speeches and one from Die Linke, German word lists for emotion and reason translated from the English lists of Gennaro and Ash, all coders are models.
