-- Marketing Mix Model Data Extraction Queries
-- These queries extract eCommerce sales and marketing data for MMM analysis

-- =====================================================
-- 1. SALES DATA EXTRACTION
-- =====================================================

-- Extract daily sales data with key metrics
-- This query should be adapted to your specific eCommerce database schema

WITH daily_sales AS (
    SELECT 
        DATE(order_date) as date,
        SUM(total_amount) as sales,
        SUM(quantity) as units_sold,
        COUNT(DISTINCT order_id) as orders,
        COUNT(DISTINCT customer_id) as unique_customers,
        AVG(total_amount) as avg_order_value
    FROM orders 
    WHERE order_date >= '2022-01-01' 
        AND order_date <= '2023-12-31'
        AND status = 'completed'
    GROUP BY DATE(order_date)
),

-- Add revenue breakdown by product categories
category_sales AS (
    SELECT 
        DATE(o.order_date) as date,
        pc.category_name,
        SUM(oi.price * oi.quantity) as category_revenue
    FROM orders o
    JOIN order_items oi ON o.order_id = oi.order_id
    JOIN products p ON oi.product_id = p.product_id
    JOIN product_categories pc ON p.category_id = pc.category_id
    WHERE o.order_date >= '2022-01-01' 
        AND o.order_date <= '2023-12-31'
        AND o.status = 'completed'
    GROUP BY DATE(o.order_date), pc.category_name
)

SELECT 
    ds.*,
    -- Add seasonal indicators
    EXTRACT(MONTH FROM ds.date) as month,
    EXTRACT(DOW FROM ds.date) as day_of_week,
    CASE WHEN EXTRACT(DOW FROM ds.date) IN (0, 6) THEN 1 ELSE 0 END as is_weekend,
    
    -- Add holiday flags (customize for your region)
    CASE 
        WHEN ds.date IN ('2022-01-01', '2022-07-04', '2022-11-24', '2022-12-25',
                        '2023-01-01', '2023-07-04', '2023-11-23', '2023-12-25') 
        THEN 1 ELSE 0 
    END as is_holiday
    
FROM daily_sales ds
ORDER BY ds.date;

-- =====================================================
-- 2. MARKETING SPEND DATA EXTRACTION
-- =====================================================

-- Extract daily marketing spend by channel
-- Assumes marketing spend data is stored in a campaigns table

WITH marketing_spend AS (
    SELECT 
        DATE(campaign_date) as date,
        channel,
        SUM(spend) as daily_spend,
        SUM(impressions) as daily_impressions,
        SUM(clicks) as daily_clicks,
        SUM(conversions) as daily_conversions
    FROM marketing_campaigns
    WHERE campaign_date >= '2022-01-01' 
        AND campaign_date <= '2023-12-31'
        AND status = 'active'
    GROUP BY DATE(campaign_date), channel
),

-- Pivot the data to have one column per channel
pivoted_spend AS (
    SELECT 
        date,
        SUM(CASE WHEN channel = 'google_ads' THEN daily_spend ELSE 0 END) as google_ads_spend,
        SUM(CASE WHEN channel = 'meta_ads' THEN daily_spend ELSE 0 END) as meta_ads_spend,
        SUM(CASE WHEN channel = 'tiktok_ads' THEN daily_spend ELSE 0 END) as tiktok_ads_spend,
        SUM(CASE WHEN channel = 'email' THEN daily_spend ELSE 0 END) as email_spend,
        SUM(CASE WHEN channel = 'display' THEN daily_spend ELSE 0 END) as display_spend,
        
        SUM(CASE WHEN channel = 'google_ads' THEN daily_impressions ELSE 0 END) as google_ads_impressions,
        SUM(CASE WHEN channel = 'meta_ads' THEN daily_impressions ELSE 0 END) as meta_ads_impressions,
        SUM(CASE WHEN channel = 'tiktok_ads' THEN daily_impressions ELSE 0 END) as tiktok_ads_impressions,
        SUM(CASE WHEN channel = 'email' THEN daily_impressions ELSE 0 END) as email_impressions,
        SUM(CASE WHEN channel = 'display' THEN daily_impressions ELSE 0 END) as display_impressions,
        
        SUM(CASE WHEN channel = 'google_ads' THEN daily_clicks ELSE 0 END) as google_ads_clicks,
        SUM(CASE WHEN channel = 'meta_ads' THEN daily_clicks ELSE 0 END) as meta_ads_clicks,
        SUM(CASE WHEN channel = 'tiktok_ads' THEN daily_clicks ELSE 0 END) as tiktok_ads_clicks,
        SUM(CASE WHEN channel = 'email' THEN daily_clicks ELSE 0 END) as email_clicks,
        SUM(CASE WHEN channel = 'display' THEN daily_clicks ELSE 0 END) as display_clicks
        
    FROM marketing_spend
    GROUP BY date
)

SELECT *
FROM pivoted_spend
ORDER BY date;

-- =====================================================
-- 3. EXTERNAL FACTORS DATA EXTRACTION
-- =====================================================

-- Extract external factors that might influence sales
-- These could come from various sources and tables

WITH external_factors AS (
    SELECT 
        date,
        temperature,
        weather_condition,
        economic_index,
        competitor_price_index,
        stock_market_index
    FROM daily_external_data
    WHERE date >= '2022-01-01' 
        AND date <= '2023-12-31'
),

-- Add promotion and marketing event flags
promotion_events AS (
    SELECT 
        DATE(start_date) as date,
        promotion_type,
        discount_percentage,
        CASE WHEN promotion_type IN ('flash_sale', 'seasonal_sale') THEN 1 ELSE 0 END as promotion_flag
    FROM promotions
    WHERE start_date >= '2022-01-01' 
        AND end_date <= '2023-12-31'
        AND status = 'active'
)

SELECT 
    ef.*,
    COALESCE(pe.promotion_flag, 0) as promotion_flag,
    COALESCE(pe.discount_percentage, 0) as discount_percentage
FROM external_factors ef
LEFT JOIN promotion_events pe ON ef.date = pe.date
ORDER BY ef.date;

-- =====================================================
-- 4. COMPREHENSIVE DATA COMBINATION QUERY
-- =====================================================

-- Combine all data sources for MMM analysis
-- This is the main query to create the modeling dataset

WITH sales_data AS (
    SELECT 
        DATE(order_date) as date,
        SUM(total_amount) as sales,
        SUM(quantity) as units_sold,
        COUNT(DISTINCT order_id) as orders,
        COUNT(DISTINCT customer_id) as unique_customers,
        AVG(total_amount) as avg_order_value
    FROM orders 
    WHERE order_date >= '2022-01-01' 
        AND order_date <= '2023-12-31'
        AND status = 'completed'
    GROUP BY DATE(order_date)
),

marketing_data AS (
    SELECT 
        DATE(campaign_date) as date,
        SUM(CASE WHEN channel = 'google_ads' THEN spend ELSE 0 END) as google_ads_spend,
        SUM(CASE WHEN channel = 'meta_ads' THEN spend ELSE 0 END) as meta_ads_spend,
        SUM(CASE WHEN channel = 'tiktok_ads' THEN spend ELSE 0 END) as tiktok_ads_spend,
        SUM(CASE WHEN channel = 'email' THEN spend ELSE 0 END) as email_spend,
        SUM(CASE WHEN channel = 'display' THEN spend ELSE 0 END) as display_spend,
        
        SUM(CASE WHEN channel = 'google_ads' THEN impressions ELSE 0 END) as google_ads_impressions,
        SUM(CASE WHEN channel = 'meta_ads' THEN impressions ELSE 0 END) as meta_ads_impressions,
        SUM(CASE WHEN channel = 'tiktok_ads' THEN impressions ELSE 0 END) as tiktok_ads_impressions,
        
        SUM(CASE WHEN channel = 'google_ads' THEN clicks ELSE 0 END) as google_ads_clicks,
        SUM(CASE WHEN channel = 'meta_ads' THEN clicks ELSE 0 END) as meta_ads_clicks,
        SUM(CASE WHEN channel = 'tiktok_ads' THEN clicks ELSE 0 END) as tiktok_ads_clicks
    FROM marketing_campaigns
    WHERE campaign_date >= '2022-01-01' 
        AND campaign_date <= '2023-12-31'
    GROUP BY DATE(campaign_date)
),

external_data AS (
    SELECT 
        date,
        temperature,
        economic_index,
        competitor_activity_index,
        CASE WHEN date IN (
            '2022-01-01', '2022-07-04', '2022-11-24', '2022-12-25',
            '2023-01-01', '2023-07-04', '2023-11-23', '2023-12-25'
        ) THEN 1 ELSE 0 END as holiday_flag
    FROM daily_external_data
    WHERE date >= '2022-01-01' 
        AND date <= '2023-12-31'
)

SELECT 
    s.date,
    
    -- Sales metrics
    COALESCE(s.sales, 0) as sales,
    COALESCE(s.units_sold, 0) as units_sold,
    COALESCE(s.orders, 0) as orders,
    COALESCE(s.unique_customers, 0) as unique_customers,
    COALESCE(s.avg_order_value, 0) as avg_order_value,
    
    -- Marketing spend
    COALESCE(m.google_ads_spend, 0) as google_ads_spend,
    COALESCE(m.meta_ads_spend, 0) as meta_ads_spend,
    COALESCE(m.tiktok_ads_spend, 0) as tiktok_ads_spend,
    COALESCE(m.email_spend, 0) as email_spend,
    COALESCE(m.display_spend, 0) as display_spend,
    
    -- Marketing performance
    COALESCE(m.google_ads_impressions, 0) as google_ads_impressions,
    COALESCE(m.meta_ads_impressions, 0) as meta_ads_impressions,
    COALESCE(m.tiktok_ads_impressions, 0) as tiktok_ads_impressions,
    
    COALESCE(m.google_ads_clicks, 0) as google_ads_clicks,
    COALESCE(m.meta_ads_clicks, 0) as meta_ads_clicks,
    COALESCE(m.tiktok_ads_clicks, 0) as tiktok_ads_clicks,
    
    -- External factors
    COALESCE(e.temperature, 20) as temperature,
    COALESCE(e.economic_index, 100) as economic_index,
    COALESCE(e.competitor_activity_index, 1) as competitor_activity,
    COALESCE(e.holiday_flag, 0) as holiday_flag,
    
    -- Time features
    EXTRACT(YEAR FROM s.date) as year,
    EXTRACT(MONTH FROM s.date) as month,
    EXTRACT(DOW FROM s.date) as day_of_week,
    CASE WHEN EXTRACT(DOW FROM s.date) IN (0, 6) THEN 1 ELSE 0 END as is_weekend

FROM sales_data s
LEFT JOIN marketing_data m ON s.date = m.date
LEFT JOIN external_data e ON s.date = e.date
WHERE s.date IS NOT NULL
ORDER BY s.date;

-- =====================================================
-- 5. DATA QUALITY CHECKS
-- =====================================================

-- Check for data completeness and quality issues

-- Missing data check
SELECT 
    'sales' as metric,
    COUNT(*) as total_days,
    COUNT(CASE WHEN sales IS NULL OR sales = 0 THEN 1 END) as missing_days,
    ROUND(COUNT(CASE WHEN sales IS NULL OR sales = 0 THEN 1 END) * 100.0 / COUNT(*), 2) as missing_percentage
FROM daily_sales_marketing_data
UNION ALL
SELECT 
    'google_ads_spend' as metric,
    COUNT(*) as total_days,
    COUNT(CASE WHEN google_ads_spend IS NULL THEN 1 END) as missing_days,
    ROUND(COUNT(CASE WHEN google_ads_spend IS NULL THEN 1 END) * 100.0 / COUNT(*), 2) as missing_percentage
FROM daily_sales_marketing_data;

-- Outlier detection
WITH sales_stats AS (
    SELECT 
        AVG(sales) as mean_sales,
        STDDEV(sales) as std_sales,
        PERCENTILE_CONT(0.25) WITHIN GROUP (ORDER BY sales) as q1_sales,
        PERCENTILE_CONT(0.75) WITHIN GROUP (ORDER BY sales) as q3_sales
    FROM daily_sales_marketing_data
)

SELECT 
    date,
    sales,
    CASE 
        WHEN sales > (SELECT mean_sales + 3 * std_sales FROM sales_stats) THEN 'High Outlier'
        WHEN sales < (SELECT mean_sales - 3 * std_sales FROM sales_stats) THEN 'Low Outlier'
        ELSE 'Normal'
    END as outlier_flag
FROM daily_sales_marketing_data
WHERE sales > (SELECT mean_sales + 3 * std_sales FROM sales_stats)
   OR sales < (SELECT mean_sales - 3 * std_sales FROM sales_stats)
ORDER BY date;

-- =====================================================
-- 6. PERFORMANCE SUMMARY QUERIES
-- =====================================================

-- Channel performance summary
SELECT 
    'Google Ads' as channel,
    SUM(google_ads_spend) as total_spend,
    SUM(sales) as total_sales_on_spend_days,
    ROUND(SUM(sales) / NULLIF(SUM(google_ads_spend), 0), 2) as roas,
    COUNT(CASE WHEN google_ads_spend > 0 THEN 1 END) as active_days
FROM daily_sales_marketing_data
WHERE google_ads_spend > 0

UNION ALL

SELECT 
    'Meta Ads' as channel,
    SUM(meta_ads_spend) as total_spend,
    SUM(sales) as total_sales_on_spend_days,
    ROUND(SUM(sales) / NULLIF(SUM(meta_ads_spend), 0), 2) as roas,
    COUNT(CASE WHEN meta_ads_spend > 0 THEN 1 END) as active_days
FROM daily_sales_marketing_data
WHERE meta_ads_spend > 0

UNION ALL

SELECT 
    'TikTok Ads' as channel,
    SUM(tiktok_ads_spend) as total_spend,
    SUM(sales) as total_sales_on_spend_days,
    ROUND(SUM(sales) / NULLIF(SUM(tiktok_ads_spend), 0), 2) as roas,
    COUNT(CASE WHEN tiktok_ads_spend > 0 THEN 1 END) as active_days
FROM daily_sales_marketing_data
WHERE tiktok_ads_spend > 0

ORDER BY roas DESC;
