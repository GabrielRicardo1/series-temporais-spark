-- Course rows, unchanged. data_cadastro is left to its default (the load date).
INSERT INTO dbadmin.dsa_clientes (nome, email, telefone, cidade, estado)
VALUES
    ('Bob Silva', 'joao.silva@dsateste.com', '11999999999', 'Fortaleza', 'CE'),
    ('Maria Oliveira', 'maria.oliveira@dsateste.com', '21988888888', 'Rio de Janeiro', 'RJ'),
    ('Carlos Santos', 'carlos.santos@dsateste.com', '31977777777', 'Belo Horizonte', 'MG'),
    ('Ana Costa', 'ana.costa@dsateste.com', '41966666666', 'Curitiba', 'PR'),
    ('Paula Souza', 'paula.souza@dsateste.com', '51955555555', 'Porto Alegre', 'RS');

INSERT INTO dbadmin.dsa_vendas (cliente_id, data_venda, valor_total, produto, quantidade)
VALUES
    (1, '2024-11-20', 150.00, 'Smartphone', 1),
    (1, '2024-11-21', 300.00, 'Notebook', 1),
    (2, '2024-11-20', 50.00, 'Livro', 2),
    (3, '2024-11-19', 200.00, 'Monitor', 1),
    (4, '2024-11-18', 80.00, 'Teclado', 2),
    (5, '2024-11-20', 120.00, 'Mouse', 4);
