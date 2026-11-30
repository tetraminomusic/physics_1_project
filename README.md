# Струна гитары и рояля

Проект А2 по вычислительной механике. Программа рассчитывает колебания струны,
показывает спектр звука и позволяет послушать результат. В работе сравниваются
две численные схемы и исследуется влияние жёсткости струны, места щипка и ладов.

**Авторы:** Малых Кирилл Романович, Новошицкая Анна Николаевна.

**Группа:** P3232. **Преподаватель:** Конев Никита Владимирович.

## Файлы проекта

| Файл | Ссылка |
|---|---|
| Отчёт | [Word](docs/report.docx), [PDF](docs/report.pdf) |
| Презентация | [PowerPoint](docs/presentation.pptx), [PDF](docs/presentation.pdf) |
| Подготовка к защите | [Теория и вопросы](docs/study_guide.pdf), [план доклада](docs/speaker_notes.txt) |
| Результаты расчётов | [results.json](output/data/results.json) |
| Примеры звука | [WAV](output/audio) |

## Запуск

Нужен Python 3.12 с Tkinter. Сначала скачайте репозиторий:

```bash
git clone https://github.com/tetraminomusic/physics_1_project.git
cd physics_1_project
```

**macOS и Linux:**

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python main.py
```

**Windows:**

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe main.py
```

Если в Windows нет команды `py`, используйте `python`. На Linux может
понадобиться пакет `python3-tk`, а для звука — `paplay` или `aplay`.
Интернет нужен только для установки библиотек.

В окне можно выбрать струну, поменять параметры, включить контакт с ладами
и нажать «Рассчитать и обновить». Доступны анимация, спектр, спектрограмма,
эквалайзер, прослушивание и сохранение WAV.

## Как повторить расчёты

Из корня репозитория выполните:

```bash
.venv/bin/python -m scripts.experiments
```

На Windows используйте `.venv\Scripts\python.exe` вместо `.venv/bin/python`.
Команда заново строит все графики из таблицы, записывает шесть примеров звука
и обновляет `output/data/results.json`. Предыдущие результаты перезаписываются.
Параметры опытов находятся в [scripts/experiments.py](scripts/experiments.py).
Время расчёта зависит от компьютера.

| График | Что показано |
|---|---|
| [space_convergence.png](output/figures/space_convergence.png) | Ошибка частоты при уменьшении шага сетки |
| [time_convergence.png](output/figures/time_convergence.png) | Ошибка двух схем при уменьшении шага времени |
| [accuracy_cost.png](output/figures/accuracy_cost.png) | Точность и время расчёта |
| [energy.png](output/figures/energy.png) | Сохранение энергии без затухания и ладов |
| [stability.png](output/figures/stability.png) | Допустимый шаг явной схемы для разных струн |
| [dispersion.png](output/figures/dispersion.png) | Как численная схема смещает частоты |
| [windows.png](output/figures/windows.png) | Точность определения частоты по спектру |
| [fft_timing.png](output/figures/fft_timing.png) | Время работы БПФ и прямого ДПФ |
| [pluck.png](output/figures/pluck.png) | Влияние места щипка на обертоны |
| [inharmonicity.png](output/figures/inharmonicity.png) | Негармоничность гитарных и рояльных струн |
| [contact_convergence.png](output/figures/contact_convergence.png) | Ошибка энергии при контакте с ладами |
| [fret_spectrum.png](output/figures/fret_spectrum.png) | Спектр с ладами и без них |
| [spectrogram.png](output/figures/spectrogram.png) | Изменение спектра во времени |
| [string.png](output/figures/string.png) | Форма струны и расположение ладов |

## Тесты

```bash
.venv/bin/python -m pytest -q
```

В проекте 82 теста: 81 расчётный и один для окна. Тест окна запускается отдельно:

```bash
.venv/bin/python -m pytest --gui tests/test_gui.py -q
```

Последний запуск: все 82 теста прошли. Результаты сохранены в файлах
[core_test_results.xml](output/data/core_test_results.xml) и
[gui_test_results.xml](output/data/gui_test_results.xml).

## Основные результаты

- Обе схемы дают второй порядок точности по времени, а разностная сетка — по координате.
- Большой шаг и грубая сетка искажают частоты. Для гитарной струны эта ошибка
  может оказаться больше самой негармоничности.
- Место щипка меняет амплитуды обертонов, а контакт с ладами усиливает высокие частоты.

Корпус инструмента и излучение звука в модели не учитываются. Формулы,
подробные проверки и выводы приведены в отчёте.
