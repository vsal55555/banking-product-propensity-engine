CREATE DATABASE BankingProductRecommendationDB;
GO

USE BankingProductRecommendationDB;
GO

SELECT name
FROM sys.databases
WHERE name = 'BankingProductRecommendationDB';

CREATE TABLE dbo.Customers
(
    CustomerID VARCHAR(20) PRIMARY KEY,

    CustomerSegment VARCHAR(30) NOT NULL,

    AgeGroup VARCHAR(20) NULL,

    Occupation VARCHAR(50) NULL,

    MonthlyIncome DECIMAL(18,2) NULL,

    CustomerSince DATE NOT NULL,

    Region VARCHAR(50) NULL,

    MarketingConsent BIT NOT NULL DEFAULT 0,

    CreatedAt DATETIME2 NOT NULL
        DEFAULT SYSUTCDATETIME()
);

CREATE TABLE dbo.Accounts
(
    AccountID VARCHAR(20) PRIMARY KEY,

    CustomerID VARCHAR(20) NOT NULL,

    AccountType VARCHAR(30) NOT NULL,

    OpenDate DATE NOT NULL,

    CloseDate DATE NULL,

    CurrentBalance DECIMAL(18,2) NOT NULL
        DEFAULT 0,

    AccountStatus VARCHAR(20) NOT NULL,

    CONSTRAINT FK_Accounts_Customers
        FOREIGN KEY (CustomerID)
        REFERENCES dbo.Customers(CustomerID),

    CONSTRAINT CK_Accounts_Dates
        CHECK (
            CloseDate IS NULL
            OR CloseDate >= OpenDate
        )
);

CREATE TABLE dbo.Transactions
(
    TransactionID BIGINT IDENTITY(1,1)
        PRIMARY KEY,

    AccountID VARCHAR(20) NOT NULL,

    TransactionDate DATETIME2 NOT NULL,

    TransactionType VARCHAR(30) NOT NULL,

    TransactionChannel VARCHAR(30) NOT NULL,

    TransactionAmount DECIMAL(18,2) NOT NULL,

    TransactionStatus VARCHAR(20) NOT NULL,

    CreatedAt DATETIME2 NOT NULL
        DEFAULT SYSUTCDATETIME(),

    CONSTRAINT FK_Transactions_Accounts
        FOREIGN KEY (AccountID)
        REFERENCES dbo.Accounts(AccountID),

    CONSTRAINT CK_Transactions_Amount
        CHECK (TransactionAmount > 0)
);

CREATE TABLE dbo.BankingProducts
(
    ProductID INT IDENTITY(1,1)
        PRIMARY KEY,

    ProductCode VARCHAR(30) NOT NULL UNIQUE,

    ProductName VARCHAR(100) NOT NULL,

    ProductCategory VARCHAR(50) NOT NULL,

    IsActive BIT NOT NULL DEFAULT 1
);

INSERT INTO dbo.BankingProducts
(
    ProductCode,
    ProductName,
    ProductCategory
)
VALUES
('MOBILE', 'Mobile Banking', 'Digital Banking'),

('DEBIT', 'Debit Card', 'Cards'),

('CREDIT', 'Credit Card', 'Cards'),

('FD', 'Fixed Deposit', 'Deposits'),

('SAVINGS', 'Savings Products', 'Deposits'),

('REMIT', 'Remittance Services', 'Remittance');

SELECT *
FROM dbo.BankingProducts;

CREATE TABLE dbo.CustomerProducts
(
    CustomerProductID BIGINT IDENTITY(1,1)
        PRIMARY KEY,

    CustomerID VARCHAR(20) NOT NULL,

    ProductID INT NOT NULL,

    ActivationDate DATE NOT NULL,

    DeactivationDate DATE NULL,

    ProductStatus VARCHAR(20) NOT NULL,

    CONSTRAINT FK_CustomerProducts_Customers
        FOREIGN KEY (CustomerID)
        REFERENCES dbo.Customers(CustomerID),

    CONSTRAINT FK_CustomerProducts_Products
        FOREIGN KEY (ProductID)
        REFERENCES dbo.BankingProducts(ProductID),

    CONSTRAINT CK_CustomerProducts_Dates
        CHECK (
            DeactivationDate IS NULL
            OR DeactivationDate >= ActivationDate
        )
);

CREATE TABLE dbo.ProductAdoptionHistory
(
    AdoptionID BIGINT IDENTITY(1,1)
        PRIMARY KEY,

    CustomerID VARCHAR(20) NOT NULL,

    ProductID INT NOT NULL,

    AdoptionDate DATE NOT NULL,

    AdoptionChannel VARCHAR(30) NULL,

    CONSTRAINT FK_Adoption_Customers
        FOREIGN KEY (CustomerID)
        REFERENCES dbo.Customers(CustomerID),

    CONSTRAINT FK_Adoption_Products
        FOREIGN KEY (ProductID)
        REFERENCES dbo.BankingProducts(ProductID),

    CONSTRAINT UQ_ProductAdoption
        UNIQUE (
            CustomerID,
            ProductID,
            AdoptionDate
        )
);

CREATE INDEX IX_Accounts_CustomerID
ON dbo.Accounts(CustomerID);

CREATE INDEX IX_Transactions_AccountID_Date
ON dbo.Transactions
(
    AccountID,
    TransactionDate
);

CREATE INDEX IX_CustomerProducts_Customer_Product
ON dbo.CustomerProducts
(
    CustomerID,
    ProductID,
    ActivationDate
);

CREATE INDEX IX_ProductAdoption_Customer_Product_Date
ON dbo.ProductAdoptionHistory
(
    CustomerID,
    ProductID,
    AdoptionDate
);

USE BankingProductRecommendationDB;
GO

SELECT
    TABLE_NAME
FROM INFORMATION_SCHEMA.TABLES
WHERE TABLE_SCHEMA = 'dbo'
    AND TABLE_TYPE = 'BASE TABLE'
ORDER BY TABLE_NAME;

SELECT
    fk.name AS ForeignKeyName,
    OBJECT_NAME(fk.parent_object_id)
        AS ChildTable,
    OBJECT_NAME(fk.referenced_object_id)
        AS ParentTable
FROM sys.foreign_keys fk
ORDER BY ChildTable;