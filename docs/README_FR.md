# Moteur de value betting football (paper)

Le principe : un **modèle statistique** estime la probabilité de chaque issue d'un match (victoire domicile,
nul, victoire extérieur), on la compare à la **probabilité contenue dans la cote** du bookmaker, et on ne
retient que les paris où l'écart est assez grand. Le programme **ne mise jamais d'argent** : il propose des
paris fictifs, les suit et mesure s'il bat vraiment le marché.

> Cadre légal : en France, seuls les bookmakers agréés par l'ANJ sont légaux (liste sur anj.fr).
> Les marchés de prédiction type Polymarket sont considérés comme des jeux d'argent illégaux et sont bloqués.

## Démarrage (Windows)

| Étape | Script | Ce qui se passe |
|---|---|---|
| 1 | `scripts\installer.bat` | Crée `.venv`, installe les dépendances, lance les tests (une seule fois) |
| 2 | `scripts\telecharger.bat` | Télécharge ~10 saisons de résultats + cotes sur football-data.co.uk (2-3 min) |
| 3 | `scripts\backtest.bat` | Rejoue le passé avec les vraies cotes → `reports\dernier_backtest.txt` |
| 4 | `scripts\mise_a_jour.bat` | Chaque semaine : règle les paris fictifs passés, propose ceux des matchs à venir |
| 5 | `scripts\dashboard.bat` | Dashboard sur http://127.0.0.1:8502 (garder la fenêtre ouverte) |

`scripts\demo.bat` fonctionne sans connexion (vrais résultats, cotes simulées) pour voir la mécanique.

## Comment ça marche

1. **Données** — résultats et cotes historiques (moyenne du marché, meilleure cote, Pinnacle, Bet365,
   cotes d'ouverture et de clôture) de football-data.co.uk, gratuit.
2. **Modèle Dixon-Coles** — estime la force offensive et défensive de chaque équipe et l'avantage du
   terrain, en donnant plus de poids aux matchs récents. Il en déduit la probabilité de chaque score,
   donc de chaque issue. Il est réentraîné chaque semaine sur les seuls matchs déjà joués : aucune
   information future n'est utilisée (vérifié par les tests).
3. **Comparaison au marché** — la cote est convertie en probabilité après retrait de la marge du
   bookmaker. Par défaut, la probabilité retenue est un mélange 50 % modèle / 50 % marché (Pinnacle),
   car le marché est généralement plus précis qu'un modèle simple.
4. **Sélection** — on parie si `probabilité × cote − 1 ≥ 5 %`, cote entre 1,5 et 6, équipes assez connues
   du modèle. Une seule issue par match.
5. **Mise** — quart de Kelly, plafonnée à 2 % de la bankroll par pari.
6. **Mesure** — ROI avec intervalle de confiance, et surtout **CLV** (closing line value) : la cote
   prise était-elle meilleure que la cote de clôture ? Battre la clôture de façon régulière est le
   meilleur signe d'un vrai avantage ; le ROI sur quelques centaines de paris dépend beaucoup de la chance.

Les cotes françaises (Winamax, Betclic, Unibet…) ne sont pas dans les données gratuites. Le backtest les
simule en appliquant une marge de 8 % aux cotes moyennes du marché (`fr_margin` dans `config\settings.yaml`).
Pour chaque pari proposé, le dashboard affiche la **cote minimale à trouver** chez ton bookmaker : en dessous,
le pari n'a plus de valeur.

## Réglages

Tout est dans `config\settings.yaml` : championnats, saisons, paramètres du modèle, seuils, mises, garde-fous.
Codes des championnats : F1 Ligue 1, F2 Ligue 2, E0 Premier League, E1 Championship, D1 Bundesliga,
SP1 Liga, I1 Serie A, N1 Eredivisie, P1 Portugal, B1 Belgique, T1 Turquie, G1 Grèce, SC0 Écosse.

Attention au surapprentissage : en testant beaucoup de réglages sur le même passé, on finit toujours par en
trouver un qui « marchait » par hasard. Choisis tes réglages, puis valide-les en **paper** sur les matchs à venir.

## Ce qu'il faut savoir avant tout argent réel

- Les bookmakers ont une marge sur chaque pari : la plupart des parieurs, et la plupart des modèles, perdent.
- Les bookmakers limitent souvent les comptes qui gagnent régulièrement.
- Même avec un vrai avantage, des séries de 15 à 20 paris perdants sont normales.
- La page **Garde-fous** du dashboard liste les conditions minimales (≥ 300 paris fictifs, CLV positif…).
- Ne mise que ce que tu acceptes de perdre entièrement ; ne cherche jamais à « te refaire ».
- Aide et écoute : **Joueurs Info Service — 09 74 75 13 13** (appel non surtaxé).
