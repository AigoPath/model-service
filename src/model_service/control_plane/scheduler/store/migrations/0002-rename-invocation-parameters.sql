-- Rename a stored invocation's `configuration` to `parameters`, as the
-- application now reads and writes it.
-- depends: 0001-create-executions

UPDATE executions
SET invocation = (invocation - 'configuration')
    || jsonb_build_object('parameters', invocation->'configuration')
WHERE invocation ? 'configuration';
