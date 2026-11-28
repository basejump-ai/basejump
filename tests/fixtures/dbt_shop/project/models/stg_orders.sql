{{ config(materialized='ephemeral') }}
select id as order_id, customer_id, status, amount from {{ ref('raw_orders') }}
