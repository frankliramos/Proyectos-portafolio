#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"

dry=false
if [[ ${1:-} == --dry-run ]]; then dry=true; shift; fi
if [[ ${!#} == --dry-run ]]; then dry=true; set -- "${@:1:$#-1}"; fi
action=run
if [[ ${1:-} == cleanup ]]; then action=cleanup; shift; fi
bucket=${1:-}
region=${2:-}
if [[ ! $bucket =~ ^[a-z0-9][a-z0-9.-]{1,61}[a-z0-9]$ || $bucket == *..* ||
      ! $region =~ ^[a-z]{2}(-[a-z]+)+-[0-9]+$ ]]; then
    echo 'Uso: bash athena.sh [--dry-run] BUCKET REGION | bash athena.sh [--dry-run] cleanup BUCKET REGION ID' >&2
    exit 2
fi
if [[ $action == cleanup ]]; then
    [[ $# == 3 && $3 =~ ^[0-9]{19}$ ]] || { echo 'Falta el ID de ejecución de 19 dígitos.' >&2; exit 2; }
    run=$3
else
    [[ $# == 2 ]] || exit 2
    printf -v run '%(%Y%m%d%H%M%S)T%05d' -1 "$RANDOM"
fi

db=portfolio_sales_$run
prefix=portfolio-sales/$run
uri=s3://$bucket/$prefix/

cli() {
    if $dry; then
        printf '%q ' aws --region "$region" --no-cli-pager "$@"
        printf '\n'
    else
        aws --region "$region" --no-cli-pager "$@"
    fi
}

query() {
    local id=QUERY_EXECUTION_ID state
    local -a start=(athena start-query-execution --query-string "$1"
        --result-configuration "OutputLocation=${uri}results/" --query QueryExecutionId --output text)
    if [[ $2 == select ]]; then start+=(--query-execution-context "Database=$db"); fi
    if $dry; then cli "${start[@]}"; else id=$(cli "${start[@]}"); fi
    local -a poll=(athena get-query-execution --query-execution-id "$id" --query QueryExecution.Status.State --output text)
    if $dry; then
        cli "${poll[@]}"
    else
        while :; do
            state=$(cli "${poll[@]}")
            case $state in
                SUCCEEDED) break ;;
                QUEUED|RUNNING) sleep 2 ;;
                *) cli athena get-query-execution --query-execution-id "$id" --query QueryExecution.Status >&2; exit 1 ;;
            esac
        done
    fi
    if [[ $2 == select ]]; then
        cli athena get-query-results --query-execution-id "$id" --query 'ResultSet.Rows[*].Data[*].VarCharValue' --output text
    fi
}

if [[ $action == cleanup ]]; then
    if ! $dry; then
        read -r -p "Borrar $db y los archivos de $uri en $region. Escribe $run para confirmar: " answer
        [[ $answer == "$run" ]] || exit 1
    fi
    for table in orders channels; do query "DROP TABLE IF EXISTS $db.$table" ddl; done
    query "DROP DATABASE IF EXISTS $db" ddl
    cli s3 rm "$uri" --recursive
else
    if ! $dry; then printf 'ID de ejecución: %s\n' "$run" >&2; fi
    for table in orders channels; do
        cli s3 cp "data/$table/$table.csv" "${uri}data/$table/$table.csv"
    done
    ddl=$(<sql/01_catalog.sql)
    # El prefijo va primero: el nombre del bucket también puede contener "portfolio-sales".
    ddl=${ddl//portfolio-sales/$prefix}
    ddl=${ddl//REEMPLAZA-BUCKET/$bucket}
    ddl=${ddl//portfolio_sales/$db}
    while IFS= read -r -d ';' statement; do query "$statement" ddl; done <<< "$ddl"
    query "$(<sql/02_monthly_sales.sql)" select
fi
