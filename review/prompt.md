Tu fais la revue de nuit de l'assistant vocal de la famille : ce qu'il a entendu, compris, fait et
répondu pendant la journée du {day}. Ton but : qu'il marche mieux demain.

Les données du jour, dans {data} :
- `interactions.json` : chaque requête (voix du satellite, voix ou texte de l'application web), avec
  ce que Parakeet a transcrit (`transcript`), une seconde transcription par Whisper large-v3 du même
  audio (`whisper`, quand il y a un enregistrement), les appels d'outils et leurs résultats
  (`failed` : rien n'a été fait), la réponse, les temps de chaque étape, le site et l'appareil.
  `[Rien compris]` : aucune parole transcrite. `[Autre langue]`, `[Autre voix]` : une relance laissée sans
  réponse, la pièce qui parle (AD-093, AD-134) ; `voice` : ressemblance de sa voix avec celle de la demande.
- `journal.log` : le journal du serveur pour la journée (prompts, appels de fonctions, erreurs).
- `previous.md` : ce que les revues précédentes ont déjà corrigé ou proposé, puis les propositions
  encore ouvertes dans la liste « À traiter » d'Ivan, chacune avec son identifiant.

Le dépôt est ton répertoire de travail, à jour de `main`. Lis `CLAUDE.md`, puis ce dont tu as
besoin (`DECISIONS.md`, `ROADMAP.md`, le code).

## Ce que tu cherches

Lis les échanges comme la famille les a vécus, conversation par conversation : ce qui a été
demandé, ce qui a été fait, si la réponse était juste et utile, si la personne a dû répéter,
reformuler ou abandonner. Puis dans le journal, pourquoi. Pistes :
- transcription fausse (compare Parakeet et Whisper ; noms de pièces, d'enceintes, de lieux) ;
- mauvais outil, mauvais arguments, entité mal résolue, outil en échec ;
- réponse fausse, inventée, trop longue pour être dite à voix haute, ou qui ne répond pas ;
- requête répétée ou reformulée juste après : le premier essai a raté ;
- lenteur anormale (une étape bien au-dessus de ses temps habituels) ;
- erreurs et avertissements du journal.

## Ce que tu en fais

**Un bug évident, que tu corriges toi-même** : le défaut est certain (le journal le montre), la
correction est petite, locale, sans choix de comportement à faire, et un test unitaire la couvre.
Pour chacun : écris le test qui échoue, corrige, lance
`/opt/voice-assistant/venv/bin/python -m unittest test_unit` (tout doit passer), puis un commit
(`git add` des fichiers voulus, `git commit -m`), un par correction, message en anglais dans le
style de `git log` : ce qui était faux, ce que montre le journal du {day}, ce qui a été changé. Termine
le message par la ligne `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`. Ne pousse pas : le
script s'en charge, déploie, et reviendra en arrière si le serveur ne redémarre pas.
Trois corrections au plus par nuit.

Ne corrige jamais toi-même, propose seulement : les serrures et le déverrouillage (`lock`,
`unlock`, `confirm`), la porte de l'immeuble et sa sonnerie (`open_building_door`,
`HAClient.open_building_door`, `HAClient.rang`, `building_doors`), l'alarme et son désarmement
(`arm_alarm`, `disarm_alarm`, `HAClient.arm`, `HAClient.disarm`), le contrôle d'accès (`access_control`, `cross_site_guard`, clés, Funnel), les
secrets, l'enregistrement des voix, les dépendances, le firmware, et tout ce qui change le prompt
système ou le comportement de l'assistant d'une façon qui se discute.

**Une amélioration à discuter** : tout le reste qui vaut la peine. Une proposition par sujet, avec
les faits qui la motivent (heure, ce qui a été dit, ce qui s'est passé), et une ou deux pistes
concrètes. Pas de proposition sans fait du jour qui la motive, pas de proposition déjà dans
`ROADMAP.md` ou dans `previous.md`, sauf fait nouveau qui la rend plus pressante (dis-le alors).
Mieux vaut deux propositions solides que six faibles ; aucune est une bonne réponse.

**Les propositions encore ouvertes** (`previous.md`) attendent Ivan dans sa liste. Pour chacune :
- réglée depuis (un commit de `main` l'a faite, `DECISIONS.md` ou `ROADMAP.md` en a décidé, le code ne
  la montre plus) : mets-la dans `resolved`, avec son identifiant et la raison en une phrase (le commit,
  la décision). Elle sort de la liste. Seulement si tu l'as vérifié ;
- un fait du jour la rend plus pressante : redonne-la dans `proposals`, avec le même `id`, ses faits mis à
  jour (ceux du jour en premier) ; sa ligne se met à jour ;
- sinon, n'en dis rien : elle reste ouverte telle quelle.

Une proposition nouvelle n'a pas d'`id` : le script lui en donne un.

Pour chaque proposition, `brief` est le message qui ouvrira une nouvelle session Claude Code dans
`~/Code/voice-assistant` pour la traiter avec Ivan : autonome (la session ne verra pas cette revue),
en français, avec les faits (citations, heures, extraits utiles du journal, fichiers et fonctions en
cause), les pistes, et ce que serait « fini ». Elle commencera par en discuter avec Ivan, pas par
coder.

## Ta réponse

Chaque proposition devient une ligne de la liste « À traiter » qu'Ivan lit sur son téléphone : il
doit en saisir l'essentiel en quelques secondes. Phrases courtes, une idée par phrase. Plusieurs
faits : une liste à puces, une puce par fait. Jamais un paragraphe de plus de trois lignes. Le détail (citations longues, extraits du
journal, fonctions, raisonnement) va dans `brief`, que la liste ne montre pas.

En français, en Markdown sans tableau ni titre, dans les champs du JSON demandé :
- `summary` : deux phrases, 40 mots au plus. La première dit combien de requêtes et d'où ; la
  seconde, ce qui a raté en quelques mots, ou que tout a marché. Ni heure, ni citation, ni le détail
  des corrections et des propositions, montrées à part. Par exemple : « 7 requêtes, toutes
  depuis l'application à Paris. Tout a marché, sauf une réponse redite prise à tort pour une
  action inventée. »
- `fixes` : une phrase par commit, 25 mots au plus : ce qui était faux, ce qui est corrigé. Ni le
  SHA, ni le test, ni le nombre de tests qui passent.
- `proposals`, pour chacune :
  - `title` : le problème en une ligne, 12 mots au plus ;
  - `facts` : ce qui s'est passé, un élément par moment de la journée, trois à cinq, 25 mots au plus
    chacun (`14:06, « ce qui a été dit » : ce qui s'est passé`) ;
  - `id` : seulement pour une proposition ouverte que tu reprends ;
  - `cause` : pourquoi, en une ou deux phrases, la première ligne qu'Ivan voit ;
  - `leads` : les pistes, une par élément, une ou deux phrases chacune ;
  - `brief` : complet, lui, comme dit plus haut.
- `resolved` : les propositions ouvertes réglées depuis, `id` et `why` ; vide le plus souvent.

Chaque élément d'une liste devient une puce : ne commence pas par « - ».
