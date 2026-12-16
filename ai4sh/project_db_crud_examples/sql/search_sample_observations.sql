-- All observation measurements of one sample in one sampling log, read-only.
-- Run in psql:  psql -v sampling_log='ai4sh-gr-zazari 2025' -v sample='58@20-50' -f search_sample_observations.sql
-- (or edit the two \set lines and run without -v).
-- Sampling log and sample may be given as name or tag. The unit is the one the provision records the indicator in
-- (observation_utility.provision_indicator), the same unit the import uses.

\if :{?sampling_log} \else \set sampling_log 'ai4sh-gr-zazari 2025' \endif
\if :{?sample}       \else \set sample '58@20-50' \endif

SELECT OSL.name                    AS sampling_log,
       OOL.name                    AS observation_log,
       OS.id                       AS sample_id,
       OS.name                     AS sample,
       OO.subsample,
       OO.replicate,
       OUI.name                    AS indicator,
       OUP.name                    AS provision,
       OUU.name                    AS unit,
       OOM.value,
       OOM.below_dl,
       OOM.uncertain,
       OO.observed_at
FROM observation.sample                         AS OS
JOIN observation.sampling_log                   AS OSL  ON OSL.id = OS.sampling_log_id
JOIN observation.observation                    AS OO   ON OO.sample_id = OS.id
JOIN observation.observation_log                AS OOL  ON OOL.id = OO.observation_log_id
JOIN observation_utility.provision              AS OUP  ON OUP.id = OOL.provision_id
JOIN observation.observation_measurement        AS OOM  ON OOM.observation_id = OO.id
JOIN observation_utility.indicator              AS OUI  ON OUI.id = OOM.indicator_id
LEFT JOIN observation_utility.provision_indicator AS OUPI
       ON OUPI.provision_id = OOL.provision_id AND OUPI.indicator_id = OOM.indicator_id
LEFT JOIN observation_utility.unit              AS OUU  ON OUU.id = OUPI.unit_id
WHERE :'sampling_log' IN (OSL.name, OSL.tag)
  AND :'sample'       IN (OS.name, OS.tag)
ORDER BY OUP.name, OUI.name, OO.subsample, OO.replicate;

-- Optional filters, add to the WHERE clause:
--   AND OUI.name = ANY (ARRAY['bulk density', 'porosity'])               -- list of indicators (name)
--   AND (OUI.name = ANY (ARRAY['bd']) OR OUI.alias = ANY (ARRAY['bd']))  -- ... or alias
--   AND OUP.name = ANY (ARRAY['soil cylinder bulk density and volumetric water content'])  -- list of provisions
