Hand-written reference answer for playbook002, used only by --arm replay to check that a correct solution scores as a pass. cpa_and_roas sums the linear attribution columns: the gold does, although the yml descriptions say forty-twenty-forty.

```sql path=models/attribution_touches.sql
with sessions as (
    select * from {{ source('playbook','sessions') }}
),

customer_conversions as (
    select * from {{ source('playbook','customer_conversions') }}
),

sessions_before_conversion as (
    select
        sessions.*,
        customer_conversions.converted_at,
        customer_conversions.revenue,
        count(*) over (partition by sessions.customer_id) as total_sessions,
        row_number() over (partition by sessions.customer_id order by sessions.started_at) as session_index
    from sessions
    left join customer_conversions on sessions.customer_id = customer_conversions.customer_id
    where sessions.started_at <= customer_conversions.converted_at
        and sessions.started_at >= customer_conversions.converted_at - INTERVAL '30 days'
),

with_points as (
    select
        *,
        case
            when session_index = 1 then 1.0
            else 0.0
        end as first_touch_points,
        case
            when session_index = total_sessions then 1.0
            else 0.0
        end as last_touch_points,
        case
            when total_sessions = 1 then 1.0
            when total_sessions = 2 then 0.5
            when session_index = 1 then 0.4
            when session_index = total_sessions then 0.4
            else 0.2 / (total_sessions - 2)
        end as forty_twenty_forty_points,
        1.0 / total_sessions as linear_points,
        revenue * (case when session_index = 1 then 1.0 else 0.0 end) as first_touch_revenue,
        revenue * (case when session_index = total_sessions then 1.0 else 0.0 end) as last_touch_revenue,
        revenue * (case
            when total_sessions = 1 then 1.0
            when total_sessions = 2 then 0.5
            when session_index = 1 then 0.4
            when session_index = total_sessions then 0.4
            else 0.2 / (total_sessions - 2)
        end) as forty_twenty_forty_revenue,
        revenue * (1.0 / total_sessions) as linear_revenue
    from sessions_before_conversion
)

select * from with_points
```

```sql path=models/cpa_and_roas.sql
with touches as (
    select
        utm_source,
        sum(linear_points) as attribution_points,
        sum(linear_revenue) as attribution_revenue
    from {{ ref('attribution_touches') }}
    group by utm_source
),

spend as (
    select utm_source, sum(spend) as total_spend
    from {{ source('playbook', 'ad_spend') }}
    group by utm_source
)

select
    touches.utm_source,
    touches.attribution_points,
    touches.attribution_revenue,
    spend.total_spend,
    spend.total_spend / touches.attribution_points as cost_per_acquisition,
    touches.attribution_revenue / spend.total_spend as return_on_advertising_spend
from touches
left join spend on touches.utm_source = spend.utm_source
```
