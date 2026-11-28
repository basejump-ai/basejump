select id as customer_id, first_name, status as "Customer_Status" from {{ ref('raw_customers') }}
