# AirLLM Live

[Versione inglese](https://github.com/vroby65/airllm.asm/tree/main) · [Codice del Loop Transformer](loop/qwen_loop.py)

Live AMD64 per avviare direttamente un'API di inferenza con QEMU o Ventoy. La ISO contiene Debian 13 e Qwen2.5-7B-Instruct in due formati. Le modalità rapide usano il GGUF Q4_K_M di 4,4 GiB e la modalità loop usa i Safetensors BF16 già suddivisi in build. Chat e API funzionano offline fin dal primo avvio.

La configurazione è pensata per l'Acer Nitro V15 con Ryzen 5 7535HS e RTX 2050 da 4 GB. Usa fino a sei thread, AVX2, un contesto da 16.384 token, cache KV Q8 e una richiesta di generazione alla volta. GRUB avvia la modalità **Solo CPU** per impostazione predefinita. La voce **Nitro / Vulkan** prova la GPU NVIDIA via Mesa NVK o la GPU AMD e riparte su CPU se il server Vulkan non è pronto entro 75 secondi dal lancio. [Mesa NVK](https://docs.mesa3d.org/drivers/nvk.html)

La voce **AirLLM con loop** usa su CPU il backend AirLLM del progetto originale. Lo split fatto in build produce 28 file per i layer del decoder e tre file per embedding, norma finale e testa. La live riusa `chat.py` e `qwen_loop.py` originali. Carica un layer per volta, ripete gli indici 11–16 tre volte con interpolazione a un terzo e conserva le voci KV del primo passaggio. La generazione è più lenta delle modalità rapide, specialmente da USB e con poca cache disco.

## Avvio

Con QEMU/KVM su un host x86-64-v3, dalla cartella del progetto:

```bash
./run-qemu.sh
./run-qemu.sh uefi
```

Avvia una delle due modalità con QEMU e Python 3 sull'host. La VM usa 8 GiB, 6 vCPU e rete NAT. Il launcher prova la porta host 8080, poi 8081 e infine sceglie una porta libera. All'avvio stampa l'URL da usare. Per richiedere una porta precisa usa `AIRLLM_PORT=8082 ./run-qemu.sh`. La modalità UEFI richiede OVMF.

Per Ventoy, copia `build/airllm.asm.iso` sulla partizione dati exFAT o su un altro filesystem che supporta file oltre 4 GiB, poi seleziona l'ISO nel menu Ventoy. Usa UEFI con Secure Boot disattivato per questa immagine GRUB. Ethernet si configura via DHCP. Lascia collegato il supporto di avvio durante l'uso. [Documentazione Ventoy](https://www.ventoy.net/en/doc_grub2boot.html)

## Wi-Fi, chat e file dalla console

La console del Nitro usa la tastiera italiana fin dall'accesso. Se avvii QEMU nella console seriale, i caratteri digitati seguono la mappa della tastiera dell'host.

- `airllm-wifi` apre il menu per selezionare una rete. `airllm-wifi "Nome della rete"` chiede direttamente la password senza scriverla nella riga di comando. Il profilo viene salvato in `/etc/NetworkManager/system-connections/`. Se la scheda non compare, controlla `sudo rfkill list`, `sudo iw dev` e `sudo journalctl -b -k | grep -Ei 'mt7921|firmware'`.
- `airllm-chat` avvia la chat locale con streaming e conserva il contesto fino a `Ctrl+D`. Ogni conversazione viene salvata in `~/Dati` come file Markdown. La chat usa il server incluso nella stessa live e può funzionare offline.
- `nano ~/Dati/nota.txt` crea o modifica un file. In Nano usa `Ctrl+O`, Invio e `Ctrl+X` per salvare e uscire.

La home e i profili Wi-Fi sono scrivibili durante ogni sessione. Per ritrovarli dopo il riavvio, collega il file dati ext4 da 1 GiB incluso nella build, `build/airllm.asm-data.dat`.

In modalità CPU la lettura dei pesi dalla chiavetta prosegue al primo prompt. Se la chat segnala che il servizio si è fermato, usa `sudo journalctl -b -u airllm -n 35 --no-pager` per vedere l'errore.

**Su Ventoy**, copia `airllm.asm.iso` e `airllm.asm-data.dat` nella radice della partizione dati. Copia [ventoy.json](ventoy/ventoy.json) nella cartella `ventoy/` della chiavetta o aggiungi la voce `persistence` alla configurazione esistente. Se i file si trovano in altre cartelle, usa i relativi percorsi nel JSON. Dal menu Ventoy scegli l'avvio con il file dati. [Plugin Persistence di Ventoy](https://www.ventoy.net/en/plugin_persistence.html)

**In QEMU**, collega il disco dati così:

```bash
AIRLLM_DATA=build/airllm.asm-data.dat ./run-qemu.sh uefi
```

`airllm-info` indica se la persistenza è attiva. Spegni con `sudo poweroff` prima di rimuovere la chiavetta. Il file dati contiene anche le password Wi-Fi salvate e va custodito come la chiavetta.

## API per gli harness

Esegui `airllm-info` nella console live per leggere l'indirizzo IP e la chiave generata per l'avvio corrente. Il modello si chiama `qwen2.5-7b-instruct`. Gli harness possono eseguire i propri strumenti e restituirne il risultato al modello attraverso l'API. In modalità **AirLLM con loop** usa `/v1/models` e `/v1/chat/completions`, anche con streaming e strumenti. Le modalità **Solo CPU** e **Nitro / Vulkan** espongono gli endpoint sotto. [Documentazione di llama.cpp](https://github.com/ggml-org/llama.cpp/blob/81df3f7cfaa6f99de14e792b38d5771bf427383e/tools/server/README.md)

| Client | URL base in QEMU con porta predefinita disponibile | Endpoint |
| --- | --- | --- |
| OpenAI compatibile | `http://127.0.0.1:8080/v1` | `GET /v1/models`, `POST /v1/chat/completions`, `POST /v1/responses` |
| Anthropic compatibile | `http://127.0.0.1:8080` | `POST /v1/messages`, `POST /v1/messages/count_tokens` |

In QEMU usa la porta stampata dal launcher. All'avvio da USB usa l'IP indicato da `airllm-info` al posto di `127.0.0.1` e accedi dalla stessa rete. L'API della live usa HTTP e richiede la chiave per la generazione. La rotta pubblica `/health` segnala quando il modello è pronto.

```bash
read -rsp 'Chiave API: ' AIRLLM_KEY; echo
export AIRLLM_KEY
curl -sS http://127.0.0.1:8080/v1/chat/completions \
  -H "Authorization: Bearer $AIRLLM_KEY" -H 'Content-Type: application/json' \
  -d '{"model":"qwen2.5-7b-instruct","messages":[{"role":"user","content":"Spiega cos’è un file ISO in due frasi."}]}'
```

## Ricostruzione e test

Sul PC di build servono Docker, Git, GCC/G++, CMake, Ninja, le librerie di sviluppo Vulkan e OpenSSL, `glslc`, `grub-mkrescue` con i moduli BIOS e UEFI, `xorriso`, `mtools`, `e2fsprogs` e `uv`. Il repository contiene i sorgenti, non la ISO o i pesi del modello. Per la prima build tieni almeno 55 GiB liberi oltre allo spazio per immagini e cache Docker. Dalla radice del repository:

```bash
git clone https://github.com/ggml-org/llama.cpp.git ../llama.cpp
uv venv --python 3.12 loop/.venv
uv pip install --python loop/.venv/bin/python \
  --index-url https://download.pytorch.org/whl/cpu 'torch==2.9.1'
uv pip install --python loop/.venv/bin/python -r loop/requirements.txt

loop/.venv/bin/hf download Qwen/Qwen2.5-7B-Instruct \
  --local-dir loop/Qwen2.5-7B-Instruct

./build.sh ../llama.cpp ./loop
(cd build && sha256sum -c airllm.asm.iso.sha256)
```

La build esporta una revisione di `llama.cpp`, prepara i layer con il divisore di AirLLM e incorpora nell'immagine anche il Python portabile con le librerie della `.venv`. Alle ricostruzioni riusa i pesi in `build/model/` e `build/loop-model/`. Crea il file dati la prima volta. Le licenze del motore e del modello sono nella directory `/licenses` della ISO.

Per verificare lo split e la parità del loop con un modello di prova:

```bash
loop/.venv/bin/python tests/check_layer_package.py ./loop
```

Con la live avviata e `AIRLLM_KEY` esportata, dalla cartella del progetto:

```bash
python3 -m unittest discover -s tests -v
```

Imposta `AIRLLM_URL` se il server è raggiungibile a un indirizzo diverso da `http://127.0.0.1:8080`. Le prove coprono autenticazione, elenco modelli, generazione, streaming, chiamata a uno strumento, Responses e Messages.
