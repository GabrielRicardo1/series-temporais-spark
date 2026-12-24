-- Source database for the pipeline: customers and sales (chapter 19).
-- AUTHORIZATION dbadmin needs a role with that name, as in the course container.
CREATE SCHEMA IF NOT EXISTS dbadmin AUTHORIZATION dbadmin;

CREATE TABLE dbadmin.dsa_clientes (
    cliente_id SERIAL PRIMARY KEY,
    nome VARCHAR(100) NOT NULL,
    email VARCHAR(100) NOT NULL UNIQUE,
    telefone VARCHAR(15),
    cidade VARCHAR(50),
    estado VARCHAR(2),
    data_cadastro DATE DEFAULT CURRENT_DATE
);

CREATE TABLE dbadmin.dsa_vendas (
    venda_id SERIAL PRIMARY KEY,
    cliente_id INT NOT NULL,
    data_venda DATE NOT NULL,
    valor_total NUMERIC(10, 2) NOT NULL,
    produto VARCHAR(100),
    quantidade INT NOT NULL,
    FOREIGN KEY (cliente_id) REFERENCES dbadmin.dsa_clientes(cliente_id)
);
