-- Function translations: column translate_function in observation_utility.analysis_method_translate (2026-12-30; the file name keeps the 20261231 date).
--
-- 'none' = the formula (value * factor + addon) ** exponent, as before. Any other value names a function in
-- src/ai4sh/translate_functions.py, e.g. ece_to_ec15_texture (EC 1:5 from saturated paste EC by the texture of the
-- sample; the row formula is its fallback). New databases get the column from setup_db
-- (analysis_method_translate_v10_sql.json).
--
-- Existing database, in this order:
--   1. this file, as the table owner:
--        psql -h localhost -U karttur -d ai4sh -v ON_ERROR_STOP=1 -f add_translate_function_20261231.sql
--   2. setup/setup_processes.ipynb (re-registers manage_analysis_method_translate with the parameter translate_function)
--   3. the utility insert (adds the row ec saturated paste o.b. 1.2.311 -> ec iso 11265:1994, ece_to_ec15_texture)
-- Idempotent.

ALTER TABLE observation_utility.analysis_method_translate
    ADD COLUMN IF NOT EXISTS translate_function TEXT DEFAULT 'none';

UPDATE observation_utility.analysis_method_translate SET translate_function = 'none' WHERE translate_function IS NULL;

-- AL-K -> K+: the theoretical 1/39.1 replaced by the fit on the 42 Lonnstorp pairs (through the origin, 0.0290916116 =
-- 1/34.37). The import is insert-only, so the existing row is updated here; the inverse row (34.37416985) is new and
-- comes with the utility insert.
UPDATE observation_utility.analysis_method_translate AS T
SET factor = 0.0290916116, addon = 0, exponent = 1
FROM observation_utility.analysis_method AS S, observation_utility.analysis_method AS D
WHERE T.src_analysis_method_id = S.id AND T.dst_analysis_method_id = D.id
  AND lower(S.name) = 'k-ext al ss 028310:1993 mod' AND lower(D.name) = 'k+ iso 11260:2018';

-- Check
SELECT S.name AS src, D.name AS dst, T.factor, T.addon, T.exponent, T.translate_function
FROM observation_utility.analysis_method_translate AS T
INNER JOIN observation_utility.analysis_method AS S ON S.id = T.src_analysis_method_id
INNER JOIN observation_utility.analysis_method AS D ON D.id = T.dst_analysis_method_id
ORDER BY 1;
