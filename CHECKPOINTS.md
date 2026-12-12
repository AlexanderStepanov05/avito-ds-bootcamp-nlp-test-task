# Веса моделей

Для точного повторения сабмита на исходных CSV используйте `predict.py` и снимок промежуточного состояния из `replay/`. Для повторного инференса QA нужны чекпойнты ниже. Формат каталога совместим с `qa_offer_spans.py --checkpoint`.

| Чекпойнт | Роль | Источник обучения |
|---|---|---|
| `qa-buyer-price-kaggle` | RuBERT для сравнения точных вариантов цены | [QA RuBERT](https://www.kaggle.com/code/inker1nmaa/avito-exact-buyer-price-qa) |
| `qa-buyer-price-roberta-cold` | ruRoBERTa Large для сравнения точных вариантов цены | [QA ruRoBERTa Large](https://www.kaggle.com/code/inker1nmaa/avito-exact-buyer-price-qa-ruroberta-large) |
| `qa-buyer-price-contrast` | RuBERT с контрпредложениями для последнего ранжирования | [QA Contrast](https://www.kaggle.com/code/inker1nmaa/avito-exact-buyer-price-qa-contrast) |
| `qa-buyer-price-roberta-services-realty` | Проверка отдельных замен цены для Services и Realty | [QA Services Realty Large](https://www.kaggle.com/code/inker1nmaa/avito-exact-buyer-price-qa-services-realty-large) |
| `qa-buyer-price-rubert-services-realty` | Подтверждение отдельных замен цены на локальной валидации | [QA Services Realty](https://www.kaggle.com/code/inker1nmaa/avito-exact-buyer-price-qa-services-realty) |

Локальные контрольные суммы записаны в `results/checkpoint-manifest.json`. Архив весов хранится отдельно от кода. Ссылки Kaggle в таблице указывают на приватные прогоны, поэтому проверяющим для повторного инференса понадобится отдельно переданный архив.

Предыдущие этапы ансамбля зафиксированы в `replay/`. Для предварительных моделей использовались RuBERT, две эпохи ruRoBERTa Large и их усреднение, TF-IDF, модели с совместной оценкой кандидатов и два дополнительных читателя диалога. Эти более ранние этапы не пересчитываются при запуске `predict.py`.
