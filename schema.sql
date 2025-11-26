CREATE DATABASE intelli_claim;
USE intelli_claim;

CREATE TABLE policies (
  policy_number VARCHAR(20) PRIMARY KEY,
  customer_name VARCHAR(50),
  policy_type VARCHAR(30),
  policy_limit INT,
  status VARCHAR(20)
);

CREATE TABLE claims (
  claim_id INT AUTO_INCREMENT PRIMARY KEY,
  policy_number VARCHAR(20),
  claim_amount INT,
  claim_date TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
  status VARCHAR(20),
  FOREIGN KEY (policy_number) REFERENCES policies(policy_number)
);

-- Sample Life Insurance Data
INSERT INTO policies (policy_number, customer_name, policy_type, policy_limit, status) VALUES
('LIC12345', 'Priyanshi', 'Life Insurance', 50000, 'Active'),
('LIC67890', 'Ayush Sharma', 'Life Insurance', 75000, 'Active'),
('LIC98765', 'Ravi Kumar', 'Life Insurance', 100000, 'Active'),
('LIC54321', 'Sneha Kumari', 'Life Insurance', 25000, 'Active'),
('LIC11122', 'Amit Singh', 'Life Insurance', 90000, 'Active');
