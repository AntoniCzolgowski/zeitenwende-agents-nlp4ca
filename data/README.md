# Data for the replay of Plenarprotokoll 20/19 (Bundestag, 27 February 2022)

Every text an agent sees is dated before the sitting began at 11:00 on 27 February 2022.

| File | What it is | Source |
|---|---|---|
| `speeches_20_19.json` | The real debate: Scholz's government statement and the 25 speeches after it, in order, with reactions | Bundestag open data, https://dserver.bundestag.de/btp/20/20019.xml |
| `frame_20_19.json` | The chair's text around the speeches, with the four votes as announced | same |
| `motion_20_843.txt` to `motion_20_846.txt` | The four motions voted on that day | https://dserver.bundestag.de/btd/20/008/ |
| `bios_20_19.json` | Short official bios of the 26 speakers, cut at 27 Feb 2022 (terms, groups and functions that had started by then; vita clauses naming a year from 2022 on removed) | Bundestag MdB-Stammdaten (open data) |
| `wikipedia_20220227.json` | Each speaker's German Wikipedia article as it stood before 11:00 that day, plus the article on the invasion as of 10:58 | de.wikipedia.org, old revisions (revision ids and links inside), CC BY-SA 4.0 |
| `party_record_wp20.json` | The 85 speeches on Russia and Ukraine in sittings 1 to 18 of this term (26 Oct 2021 to 18 Feb 2022), passages with a keyword | Bundestag open data, 20001.xml to 20018.xml |
| `packs.json` | What each agent is given: scene, the chair's opening, the morning's news, bio, Wikipedia (about 700 words), party record (about 900 words) | built by `tools/data_prep/build_packs.py` |

The scripts that made these files are in `tools/data_prep/`.
