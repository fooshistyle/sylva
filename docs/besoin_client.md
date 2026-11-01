# Sylva : client final et besoin

## Client final

**Gestionnaires et bénévoles d'espaces naturels périurbains** : agents d'une commune ou de la Métropole,
membres d'associations naturalistes, qui suivent l'état d'une forêt comme celle de Vancia (Rillieux-la-Pape).

Ce sont des utilisateurs de terrain, motivés mais **pas forcément botanistes**.

## Contexte et problème

- Les forêts périurbaines sont colonisées par des **espèces exotiques envahissantes**. Trois sont
  présentes autour de Vancia et dans le périmètre de Sylva : l'**ailante** (*Ailanthus altissima*),
  le **robinier faux-acacia** (*Robinia pseudoacacia*) et le **laurier-cerise** (*Prunus laurocerasus*).
  Elles concurrencent les essences locales (chênes, charmes, érables...).
- Pour agir (surveiller, arracher, replanter), il faut d'abord **savoir où elles sont**. Cela passe par
  des inventaires de terrain, souvent menés par des bénévoles.
- Problème : identifier un arbre demande des compétences, surtout **en hiver**, sans feuilles, quand
  il ne reste que l'écorce, les bourgeons et la silhouette. C'est pourtant la saison où l'on intervient.

## Besoin

> « Quand je fais l'inventaire d'une parcelle, je veux identifier rapidement les arbres que je croise
> et être alerté si l'un d'eux est une espèce envahissante, même si je ne suis pas botaniste. »

## Ce que fait Sylva

1. L'utilisateur photographie un arbre (écorce, feuille, port, fleur ou fruit).
2. Sylva propose les **3 espèces les plus probables** avec un score de confiance.
3. Si la confiance est trop faible, Sylva répond **« je ne sais pas »** plutôt que de se tromper.
4. Si l'espèce est **envahissante**, Sylva l'affiche clairement (alerte).
5. Chaque identification est enregistrée (espèce, confiance, date) : l'**inventaire** est exportable.

## Critères de succès

| Critère | Cible | Pourquoi |
| --- | --- | --- |
| Précision top-3 sur les 20 espèces | ≥ 85 % | L'utilisateur choisit parmi 3 propositions |
| Rappel sur les 3 espèces envahissantes | ≥ 80 % | Rater une invasive coûte plus cher qu'une fausse alerte |
| Temps de réponse | < 2 s | Usage sur le terrain, photo après photo |
| Fonctionne sur des photos d'hiver | Mesuré sur le jeu de test Vancia | Saison d'intervention |

Les cibles chiffrées sont des objectifs de départ, à confronter aux résultats réels.

## Pourquoi pas Pl@ntNet ou Google Lens ?

Ces outils généralistes reconnaissent des milliers d'espèces, mais :
- ils ne sont pas **centrés sur les essences d'une forêt donnée**, d'où plus de confusions possibles ;
- ils ne proposent pas d'**alerte espèces envahissantes** ni d'**inventaire exportable** pour un gestionnaire ;
- Sylva est un modèle léger, spécialisé, déployable par le gestionnaire lui-même (API, voire embarqué).

## Hors périmètre

- Les espèces hors des 20 retenues : Sylva répondra « je ne sais pas » ou se trompera. C'est une limite assumée.
- L'identification réglementaire ou scientifique officielle : Sylva est une **aide**, pas un expert.
