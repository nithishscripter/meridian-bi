-- Realistic Microsoft SQL Server (T-SQL) Retail DDL (bracket quoting, IDENTITY, UNIQUEIDENTIFIER, DATETIME2, BIT)
CREATE TABLE [dbo].[Stores] (
    [StoreId] UNIQUEIDENTIFIER NOT NULL,
    [StoreName] NVARCHAR(150) NOT NULL,
    [RegionCode] VARCHAR(16) NOT NULL,
    [IsOpen] BIT NOT NULL DEFAULT 1,
    CONSTRAINT [PK_Stores] PRIMARY KEY ([StoreId])
);

CREATE TABLE [dbo].[SalesTransactions] (
    [TxnId] BIGINT IDENTITY(1,1) NOT NULL,
    [StoreId] UNIQUEIDENTIFIER NOT NULL,
    [NetAmount] MONEY NOT NULL,
    [TaxAmount] DECIMAL(10, 2) NOT NULL,
    [TxnTimestamp] DATETIME2 NOT NULL,
    CONSTRAINT [PK_SalesTransactions] PRIMARY KEY ([TxnId])
);
