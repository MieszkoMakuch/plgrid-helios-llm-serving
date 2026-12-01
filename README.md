# Uruchom model językowy dorównujący modelom komercyjnym na klastrze Helios z kartami NVIDIA GH200 w 4 krokach

> [!TIP]
> Jeśli używasz agenta AI (np. Claude Code, Codex albo OpenCode), skopiuj i wklej mu [instrukcję dla agenta (skill)](skills/serve-llm-on-helios/SKILL.md).

To repozytorium zawiera instrukcję, jak uruchomić na superkomputerze Helios w Cyfronecie modele językowe z użyciem silnika [vLLM](https://docs.vllm.ai). Instrukcja ma dwa warianty:

1. **1 karta GH200 (96 GB pamięci GPU):** model, który mieści się na jednej karcie, np. Gemma 4 26B w precyzji FP8.
2. **4 karty GH200, czyli jeden węzeł (4 × 96 GB = 384 GB):** model, który potrzebuje kilku kart połączonych łączem NVLink (około 160 GB/s między każdą parą kart), np. GLM 5.3 Flash w precyzji MXFP4.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="img/vram-dark.svg">
  <img src="img/vram-light.svg" width="800" alt="Animacja: karta GH200 ma 96 GB pamięci. Wagi Gemmy 4 26B zajmują 27 GB, a 55 GB to KV cache, który wypełniają rozmowy (jeden blok to jedna rozmowa). Potem 4 karty jednego węzła: GLM 5.3 Flash zajmuje 45 GB na każdej karcie, KV cache 31 GB na kartę, a każda rozmowa zajmuje miejsce na wszystkich czterech kartach. Karty łączy NVLink, ok. 160 GB/s między każdą parą.">
</picture>

*Wagi modelu zajmują stałą część pamięci karty, a resztę serwer przeznacza na KV cache, czyli kontekst trwających rozmów.*

Serwer udostępnia API w formacie stworzonym przez OpenAI, obsługiwanym przez większość aplikacji. Dzięki temu po otwarciu tunelu możesz korzystać z modelu w każdej aplikacji, która obsługuje to API.

## Zanim zaczniesz: załóż konto PLGrid i zdobądź grant z godzinami GPU

Obliczenia na Heliosie wykonuje się w ramach grantu PLGrid. Punkty 1 do 3 wykonasz w [portalu PLGrid](https://portal.plgrid.pl); całość opisuje [poradnik dla początkujących](https://guide.plgrid.pl/pl/portal-for-science/how-to-start/for_beginners):

1. Załóż konto i poczekaj na zatwierdzenie afiliacji.
2. Załóż zespół i złóż wniosek o grant z godzinami na kartach GPU GH200 na Heliosie (wymagania: [strona Heliosa](https://guide.plgrid.pl/pl/infrastructure/resources/supercomputers/helios)).
3. W zakładce „Usługi” włącz [dostęp do klastra Helios](https://guide.plgrid.pl/pl/computing/access_hpc).
4. Skonfiguruj [klucz SSH](https://guide.plgrid.pl/pl/computing/ssh_key).

## 1. Zaloguj się do klastra Helios i sprawdź, czy wszystko działa

Przed uruchomieniem modelu skrypt sprawdza, czy cała konfiguracja jest poprawna: grant, Apptainer (narzędzie do uruchamiania kontenerów), dostęp do modelu na Hugging Face i wolne miejsce na dysku. Model opisuje plik [`models/gemma-4-26b.env`](models/gemma-4-26b.env): nazwa modelu na Hugging Face, liczba kart i opcje vLLM dla tego modelu; pozostałe ustawienia są w skrypcie.

```bash
ssh <login>@helios.cyfronet.pl
git clone https://github.com/MieszkoMakuch/plgrid-helios-llm-serving.git
cd plgrid-helios-llm-serving
./helios-llm.sh check models/gemma-4-26b.env
```

Wynik powinien zawierać same wiersze `OK`:

```
OK   Slurm account <grant>-gpu-gh200
OK   apptainer version <wersja>
OK   RedHatAI/gemma-4-26B-A4B-it-FP8-dynamic on Hugging Face
OK   $SCRATCH: <N> GB free, the image and weights need about 39 GB
```

Każde `FIX` mówi, co poprawić. Gdy masz kilka grantów z godzinami GH200, `check` poda polecenie, które zapisze wybrany grant w pliku `.env`.

<details><summary>Szczegóły: konto w Slurmie i dyski</summary>

- Zadania na kartach GH200 zgłasza się na konto `<grant>-gpu-gh200`; skrypt dobiera je sam. Swoje granty zobaczysz poleceniem `hpc-grants`, a zajętość dysków poleceniem `hpc-fs`.
- Obraz, wagi i logi trafiają do `$SCRATCH/helios-llm`, bo `$HOME` jest mały. Helios usuwa z `$SCRATCH` pliki starsze niż 30 dni; wtedy wystarczy pobrać je ponownie.
</details>

## 2. Pobierz obraz vLLM i wagi modelu

```bash
./helios-llm.sh download models/gemma-4-26b.env
```

Pobieranie działa jako zadanie na węźle obliczeniowym, bo zgodnie z dobrą praktyką cięższych operacji nie wykonuje się na węźle logowania. Obraz pobiera się tylko raz. W zależności od rozmiaru pobieranie trwa od kilku do kilkudziesięciu minut.

<details><summary>Szczegóły: co pobieramy</summary>

- **vLLM** to silnik, który uruchamia model: wczytuje wagi i obsługuje zapytania wielu użytkowników naraz. Ma gotowe [przepisy](https://recipes.vllm.ai) dla nowych modeli (także Gemmy 4 i GLM 5.3) i obraz dla węzłów GH200 z procesorami arm64.
- **Obraz vLLM** to gotowy kontener z silnikiem, uruchamiany przez Apptainera. Skrypt ustala jego dokładną wersję, żeby za rok działał tak samo.
- **Wagi** to parametry modelu. Skrypt pobiera je z [Hugging Face](https://huggingface.co).
</details>

## 3. Uruchom serwer z modelem

Skrypt zgłasza zadanie, które uruchamia serwer vLLM, a serwer wczytuje model do pamięci karty.

```bash
./helios-llm.sh start models/gemma-4-26b.env
```

Skrypt co 5 sekund pokazuje stan zadania, a gdy serwer jest gotowy, wypisze polecenia do połączenia (jak `status` w kroku 4); Ctrl+C przerywa tylko podgląd, zadanie działa dalej.

> [!WARNING]
> Godziny GPU liczą się, dopóki zadanie działa (cały węzeł to 4 godziny GPU na godzinę), także gdy nikt nie wysyła zapytań. Gdy serwer nie jest potrzebny, zatrzymaj go (sekcja „Gdy skończysz, zatrzymaj serwer”).

Możesz to wpisać od razu po `download`: zadanie serwera zacznie się dopiero po udanym pobraniu. Trudno dokładnie przewidzieć, kiedy Slurm uruchomi zadanie. Szacowany czas startu pokazuje `squeue --me --start`, ale to tylko szacunek, a zadanie często zaczyna się dużo wcześniej. Sam start serwera trwa kilka minut.

<details><summary>Szczegóły: kolejka i limit czasu</summary>

- Kartami zarządza Slurm: przydziela je zadaniom według priorytetu. Priorytet rośnie, gdy Twój grant w ostatnich dniach zużył mało godzin, i maleje, gdy zużył dużo.
- Domyślnie serwer działa najwyżej 2 godziny. Inny limit, do 48 godzin, podasz tak: `TIME=08:00:00 ./helios-llm.sh start models/gemma-4-26b.env`. Krótszy limit ułatwia Slurmowi znalezienie wolnego miejsca między innymi zadaniami.
- Do krótkich prób na jednej karcie służy QOS `now` (klasa zadań w Slurmie) z wyższym priorytetem, do 12 godzin i jednym zadaniem naraz. Użyjesz jej tak: `SBATCH_QOS=now ./helios-llm.sh start models/gemma-4-26b.env`.
</details>

## 4. Połącz się z modelem

Polecenie `status` pokazuje, na jakim etapie jest zadanie serwera. Gdy serwer jest gotowy, wypisuje polecenia, które łączą Twój komputer z serwerem.

```bash
./helios-llm.sh status models/gemma-4-26b.env
```

Dopóki serwer się uruchamia, wynik zaczyna się od `⏳`; sprawdź ponownie za kilka minut. Gotowy serwer wygląda tak:

```
✅ The server is ready (job <zadanie> on <węzeł>, running 5:12 of 2:00:00).

1. On your own computer, open a tunnel and keep this terminal open:

   ssh -N -L 18000:<węzeł>:<port> <login>@helios.cyfronet.pl

2. In a second terminal, send a test request:

   curl http://localhost:18000/v1/chat/completions \
     -H "Authorization: Bearer <klucz>" \
     -H "Content-Type: application/json" \
     -d '{"model": "RedHatAI/gemma-4-26B-A4B-it-FP8-dynamic", "messages": [{"role": "user", "content": "Hello!"}]}'

3. In an application, use:

   address  http://localhost:18000/v1
   model    RedHatAI/gemma-4-26B-A4B-it-FP8-dynamic
   key      <klucz>
```

Tunel przekazuje port 18000 z Twojego komputera przez węzeł logowania do serwera. Gdy serwer się nie uruchomi, zadanie kończy się samo, a `status` pokazuje ścieżkę do logu z przyczyną.

<details><summary>Szczegóły: tunel i klucz</summary>

- Węzły obliczeniowe nie są dostępne z internetu, ale węzeł logowania tak, więc `ssh -L` przekazuje port z Twojego komputera do serwera na węźle.
- Serwer jest widoczny w sieci klastra, więc każde zadanie dostaje nowy, losowy klucz API, zapisany w pliku dostępnym tylko dla Ciebie.
</details>

## Gdy skończysz, zatrzymaj serwer

```bash
./helios-llm.sh stop models/gemma-4-26b.env
```

Obraz i wagi zostają w `$SCRATCH/helios-llm` na następny raz; gdy nie będą już potrzebne, usuń ten katalog.

## Uruchomienie modelu na wielu kartach

Niektóre modele potrzebują kilku kart pracujących razem. Przykład w tym repozytorium to GLM 5.3 Flash w precyzji MXFP4xFP8. Oznacza to, że model jest „skompresowany”: jego wagi zajmują ok. 182 GB, prawie 2 razy mniej niż oryginalna wersja FP8 (ok. 328 GB), dzięki czemu swobodnie mieszczą się na jednym węźle, czyli na 4 kartach GH200 z łączną pamięcią 4 × 96 GB = 384 GB. Uruchamiasz go tymi samymi poleceniami, podając plik [`models/glm-5.3-flash.env`](models/glm-5.3-flash.env):

```bash
./helios-llm.sh check models/glm-5.3-flash.env
./helios-llm.sh download models/glm-5.3-flash.env
# Pierwszy start serwera trwa ponad 10 minut
./helios-llm.sh start models/glm-5.3-flash.env
./helios-llm.sh status models/glm-5.3-flash.env
./helios-llm.sh stop models/glm-5.3-flash.env
```

> [!NOTE]
> Pełna wersja GLM 5.3 Flash (FP8) ma 154 punkty w [Epoch Capabilities Index](https://epoch.ai/models/glm-5-3-flash) (stan na 1.12.2026), co plasuje ją między komercyjnymi modelami Gemini 3 Pro (153) i Claude Opus 4.6 (156). W tym przykładzie uruchamiasz skompresowaną (skwantyzowaną) wersję modelu, który dorównuje najlepszym modelom komercyjnym sprzed około 10-12 miesięcy. 🤯

## Oczekiwana wydajność

Jedna osoba przy krótkiej rozmowie dostaje ok. 250 tokenów na sekundę z Gemmy 4 26B i ok. 200 z GLM 5.3 Flash. Przy dłuższym kontekście przepustowość dla jednej osoby maleje, a łączna przepustowość wraz ze wzrostem liczby użytkowników do pewnego momentu rośnie.

## Wskazówki

- **MTP** (multi-token prediction) to mały model pomocniczy, który przewiduje kilka kolejnych tokenów, a duży model sprawdza je za jednym razem. Przyspiesza generowanie dla każdej osoby. W Gemmie 4 to osobne wagi `-assistant`, które skrypt pobiera razem z modelem; przyspieszenie daje tylko z opcjami `--attention-backend FLASH_ATTN` i `--compilation-config` jak w pliku modelu. W GLM 5.3 MTP jest wbudowane w model.
- **Wersja vLLM:** Gemma 4 potrzebuje vLLM 0.34.0 albo nowszego. Wersja 0.32.0 ma błąd, przez który Gemma 4 generuje bardzo wolno przy długich rozmowach.
