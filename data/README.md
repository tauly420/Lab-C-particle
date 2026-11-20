# Data

| File | Part | Content |
|---|---|---|
| `Pions.txt` | 1 | 10 000 simulated pi0 -> gamma gamma decays. One event per line, no header, `;`-separated, 6 significant digits: `Injection_Z [cm]; Hit1_x; Hit1_y; Hit2_x; Hit2_y [cm]; E1; E2 [eV]` |
| `Electrons_loose_medium_tight.mat` | 2 | 881 586 ATLAS proton-proton collision events with at least two electron candidates. MATLAB (v5) struct array `Electrons`, one element per event, fields: `el_n` (number of candidates), and one value per candidate for `el_pt` [MeV], `el_eta`, `el_phi` [rad], `el_charge` (+1/-1), `el_loose`, `el_medium`, `el_tight` (1 = passes that identification level; tight implies medium implies loose). Read with `scipy.io.loadmat`. |
