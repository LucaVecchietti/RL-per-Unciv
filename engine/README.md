# Modifiche al motore di Unciv

`unciv/` è esclusa da git: qui c'è tutto il necessario per ricostruirla.

- `BASE_COMMIT`: commit di [yairm210/Unciv](https://github.com/yairm210/Unciv) da cui partire (4.20.3).
- `unciv-rl.patch`: le nostre modifiche. Unciv è distribuito con licenza MPL 2.0, che vale anche per questi file.
- `unciv-rl-5.0.10.patch`: le stesse modifiche per la **5.0.10-patch1**, la versione usata online (base: tag `5.0.10-patch1`; sorgenti in `unciv/Unciv-5.0.10`).
- `unciv-rl-4.20.8.patch`: come sopra per la 4.20.8-patch1, passo intermedio.
- `save_patch.sh`: rigenera la patch e verifica che ricostruisca i sorgenti. **Da eseguire dopo ogni modifica al motore.**

## Ricostruire da zero (Git Bash, dalla cartella del progetto)

```bash
git clone https://github.com/yairm210/Unciv unciv/Unciv
cd unciv/Unciv
git checkout "$(cat ../../engine/BASE_COMMIT)"
git apply --whitespace=nowarn ../../engine/unciv-rl.patch
# Serve il JDK 21: Gradle 8.14 non funziona con JDK 25
JAVA_HOME="C:/Program Files/Eclipse Adoptium/jdk-21.0.11.10-hotspot" ./gradlew.bat desktop:dist
cp desktop/build/libs/Unciv.jar ../Unciv.jar            # agente originale
cp desktop/build/libs/Unciv.jar ../Unciv-strategic.jar  # modalità strategica
```
