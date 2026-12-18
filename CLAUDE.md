# CLAUDE.md — minuscropique-ai-kit

Kit Python open source (MIT, sauf `voice/piper_worker/` en GPL-3.0-or-later) de briques IA. Pour l'instant, un seul sous-paquet : `voice` (STT + TTS).

## Langues

- Code, identifiants, commentaires, messages de commit : **anglais**.
- `README.md` : **anglais** (dépôt public).
- Documentation lue par Antoine (rapports, `docs/`, `PUBLICATION.md`) : **français**.
- Exception assumée : les chaînes de données héritées du watcher (`drop_reason`, avertissements de repli, signatures d'hallucination) restent telles quelles, car elles finissent dans ses artefacts JSON.

## Règles non négociables

1. **Piper isolé (GPL-3.0-or-later).** Seul `src/minuscropique_ai_kit/voice/piper_worker/__main__.py` importe `piper`. Il est lancé **par chemin de fichier**, avec **son propre interpréteur** (venv dédié, `MKIT_PIPER_PYTHON`), jamais `sys.executable`, jamais importé. Il n'importe que la bibliothèque standard et `piper`. Pas d'extra `[piper]`. `tests/test_licence.py` le vérifie.
2. **Protocole du worker figé** (drapeaux `--modele`/`--config`, clés `id`/`texte`/`length_scale`/`annuler`/`ping`, `{"frequence": …}`, trames `<IBI`) : c'est celui de Bob, qui reprendra ce worker.
3. **Hors ligne par défaut.** `stt.Config().providers == ("mlx",)` ; le modèle Whisper est lu dans le cache local (`local_files_only=True`) ; rien ne se télécharge sans `allow_download=True`. Deepgram ne tourne que s'il est listé.
4. **Clé Deepgram : seulement `DEEPGRAM_API_KEY` dans l'environnement**, fournie par l'outil de secrets de l'appelant. Jamais de valeur dans le dépôt, ni dans un champ de `Config`, ni dans un journal. Aucun appel Deepgram réel sans l'accord d'Antoine (payant).
5. **Réglages de décodage de Bob** dans `providers/mlx_local.py` : `temperature=0.0` (flottant), `condition_on_previous_text=False`, `no_speech_threshold=None`. Ne pas les rendre configurables sans raison mesurée.
6. **Contrat de données du watcher** : champs du schéma v1, chaînes `drop_reason`, `artifact_paths`/`write_artifacts`, `normalize`, `levenshtein` ne changent pas sans migration du watcher.
7. Aucun audio ni modèle dans le dépôt.

## Tests

```bash
uv sync                      # venv Python 3.12 + pytest
uv run pytest                # hors ligne, sans modèle (le marqueur `modele` est exclu)
uv run pytest -m modele      # vrais modèles, à la main sur le Mac (voir README)
```

## Publication

Dépôt GitHub public `nioto22/minuscropique-voice-kit` (le paquet Python garde le nom `minuscropique-ai-kit`). Chaque push et chaque nouveau tag exigent l'accord explicite d'Antoine. Un tag publié ne se déplace jamais : un correctif devient une nouvelle version.
