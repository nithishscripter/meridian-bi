-- Realistic MySQL / MariaDB ERP DDL (Zero explicit FKs, inline ENUMs, UNSIGNED, TINYINT(1), backticks)
CREATE TABLE `customers` (
    `cust_id` BIGINT UNSIGNED NOT NULL AUTO_INCREMENT,
    `email` VARCHAR(255) NOT NULL,
    `plan_tier` ENUM('free', 'pro', 'enterprise') NOT NULL DEFAULT 'free',
    `is_active` TINYINT(1) NOT NULL DEFAULT 1,
    `created_at` DATETIME NOT NULL,
    PRIMARY KEY (`cust_id`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;

CREATE TABLE `invoices` (
    `invoice_id` BIGINT UNSIGNED NOT NULL AUTO_INCREMENT,
    `cust_id` BIGINT UNSIGNED NOT NULL,
    `status` ENUM('draft', 'open', 'paid', 'void') NOT NULL,
    `total_amount` DECIMAL(12, 2) NOT NULL,
    `issued_at` DATETIME NOT NULL,
    PRIMARY KEY (`invoice_id`)
) ENGINE=InnoDB;

CREATE TABLE `invoice_items` (
    `item_id` BIGINT UNSIGNED NOT NULL AUTO_INCREMENT,
    `invoice_id` BIGINT UNSIGNED NOT NULL,
    `sku_code` VARCHAR(64) NOT NULL,
    `qty` INT UNSIGNED NOT NULL,
    `unit_price` DECIMAL(10, 2) NOT NULL,
    PRIMARY KEY (`item_id`)
) ENGINE=InnoDB;
